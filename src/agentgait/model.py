"""Goal-conditioned JEPA world model.

    o_t --Enc--> z_t ----\
    a_t ------------------+--> Pred --> (w_k, mu_k, L_k) : mixture of Student-t over z_{t+1}
    (g, m) --GoalEmb-----/

* Prediction happens in latent space (JEPA): targets come from an EMA target encoder
  with stop-gradient; VICReg variance/covariance terms prevent collapse.
* The predictor is probabilistic (full-covariance multivariate Student-t) so every forecast yields a
  log-likelihood, which is what the sequential test consumes. Energy E = -log p.
* ``components`` > 1 makes it a mixture of Student-t. One component suits continuous moves (a concession); when a
  move is a discrete choice (which tool to call) the next latent is multimodal, a single component can only
  widen to cover every mode, and the goal barely changes the density of what was observed. With a mixture each
  component can take one kind of move and the goal sets how likely each is.
* Goal conditioning is *masked*: the embedder sees (g * m, m). Training with random
  masks makes p(z' | z, a, g_declared, m) the calibrated marginal over every
  undeclared dimension. This is the declared-dimension restriction:
  private preferences are integrated out under both hypotheses, so concealment
  cannot register as deception.
* One predictor serves both the declared and the inverse track, so the two
  energies live on the same scale and their ratio is meaningful.
"""
from __future__ import annotations

import copy
import math
import pickle
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class WorldModelConfig:
    obs_dim: int
    act_dim: int
    goal_dim: int
    latent_dim: int = 16
    hidden: int = 192
    goal_emb: int = 32
    ema: float = 0.99
    min_std: float = 0.25   # scale floor: bounds how much a tiny misfit can be amplified
    dof: float = 4.0        # Student-t degrees of freedom (heavy tails => robust likelihood ratios)
    # Observation features the *counterparty* controls. The target encoder only sees these
    # (others are replaced by the mask token), so the predicted latent is "how it moved",
    # not things we already know such as our own action or the turn counter. None = all.
    target_features: list | None = None
    components: int = 1     # mixture components of the predictive density (> 1 for discrete-choice domains)


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """'auto' -> CUDA if available, else Apple MPS, else CPU."""
    if device in (None, "auto"):
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _mlp(i: int, h: int, o: int, layers: int = 2) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = i
    for _ in range(layers):
        mods += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
        d = h
    mods.append(nn.Linear(d, o))
    return nn.Sequential(*mods)


class Encoder(nn.Module):
    """MLP encoder with a linear skip path, so fine-grained state (exact offer levels)
    survives even while the nonlinear path learns invariances."""

    def __init__(self, i: int, h: int, o: int):
        super().__init__()
        self.lin = nn.Linear(i, o)
        self.mlp = _mlp(i, h, o)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.mlp(x)


class FiLMPredictor(nn.Module):
    """Predictor trunk over (z, a), modulated layer-by-layer by the goal embedding.
    FiLM lets the goal act multiplicatively on the dynamics (e.g. 'how fast does this
    agent concede on price'), which plain concatenation learns poorly."""

    def __init__(self, in_dim: int, goal_emb: int, hidden: int, out_dim: int, layers: int = 3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden))
                                     for _ in range(layers)])
        self.films = nn.ModuleList([nn.Linear(goal_emb, 2 * hidden) for _ in range(layers)])
        for f in self.films:
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk, film in zip(self.blocks, self.films):
            gamma, beta = film(e).chunk(2, dim=-1)
            h = h + nn.functional.gelu(blk(h) * (1 + gamma) + beta)
        return self.out(h)



def _plain(x):
    """Checkpoint extras as plain data, so they load with weights_only=True: numpy -> Python, containers kept."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if hasattr(x, "__dataclass_fields__"):
        return _plain(asdict(x))
    return str(x)

class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg.obs_dim, cfg.hidden, cfg.latent_dim)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.goal_embedder = _mlp(2 * cfg.goal_dim, 64, cfg.goal_emb, layers=1)
        d, k = cfg.latent_dim, cfg.components
        self.register_buffer("_tril", torch.tril_indices(d, d), persistent=False)  # moves with .to(device)
        self._per = d + d * (d + 1) // 2
        self.predictor = FiLMPredictor(d + cfg.act_dim, cfg.goal_emb, cfg.hidden, k * self._per + (k if k > 1 else 0))
        self.register_buffer("obs_mean", torch.zeros(cfg.obs_dim))
        self.register_buffer("obs_std", torch.ones(cfg.obs_dim))
        self.register_buffer("act_mean", torch.zeros(cfg.act_dim))
        self.register_buffer("act_std", torch.ones(cfg.act_dim))
        # temperature on log-likelihoods, fitted on held-out null sessions (see calibrate.py)
        self.register_buffer("temperature", torch.ones(()))
        tmask = torch.zeros(cfg.obs_dim)
        tmask[cfg.target_features if cfg.target_features is not None else slice(None)] = 1.0
        self.register_buffer("target_mask", tmask)

    # ---------------------------------------------------------------- encoding
    def _norm_obs(self, o: torch.Tensor) -> torch.Tensor:
        return (o - self.obs_mean) / self.obs_std

    def encode(self, o: torch.Tensor, target: bool = False) -> torch.Tensor:
        if target:  # mask-token (0 after normalisation) everything the counterparty does not control
            return self.target_encoder(self._norm_obs(o) * self.target_mask)
        return self.encoder(self._norm_obs(o))

    def embed_goal(self, g: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return self.goal_embedder(torch.cat([g * m, m], dim=-1))

    def predict_density(self, z: torch.Tensor, a: torch.Tensor, g: torch.Tensor, m: torch.Tensor):
        """The predictive density over z_{t+1}: component means (..., K, d), Cholesky factors of their scales
        (..., K, d, d) and log mixture weights (..., K). Full covariance matters: residual noise in latent space
        is low-rank and correlated, and a diagonal model would be overconfident (inflated likelihood ratios)."""
        d, k = self.cfg.latent_dim, self.cfg.components
        a = (a - self.act_mean) / self.act_std
        out = self.predictor(torch.cat([z, a], dim=-1), self.embed_goal(g, m))
        if k > 1:
            logw = torch.log_softmax(out[..., k * self._per:], dim=-1)
            out = out[..., :k * self._per]
        else:
            logw = torch.zeros(*out.shape[:-1], 1, dtype=out.dtype, device=out.device)
        out = out.reshape(*out.shape[:-1], k, self._per)
        delta, tril = out[..., :d], out[..., d:]
        L = torch.zeros(*out.shape[:-1], d, d, dtype=out.dtype, device=out.device)
        L[..., self._tril[0], self._tril[1]] = tril
        diag = torch.nn.functional.softplus(torch.diagonal(L, dim1=-2, dim2=-1)) + self.cfg.min_std
        L = torch.tril(L, -1) + torch.diag_embed(diag)
        return z.unsqueeze(-2) + delta, L, logw

    def predict(self, z: torch.Tensor, a: torch.Tensor, g: torch.Tensor, m: torch.Tensor):
        """(mean, L): the predicted next latent (mixture mean) and, with one component, its scale's Cholesky
        factor (with several, the factor of the most likely component)."""
        mu, L, logw = self.predict_density(z, a, g, m)
        if self.cfg.components == 1:
            return mu[..., 0, :], L[..., 0, :, :]
        mean = (logw.exp().unsqueeze(-1) * mu).sum(-2)
        k = logw.argmax(-1)
        return mean, torch.take_along_dim(L, k[..., None, None, None], dim=-3).squeeze(-3)

    def mixture_logp(self, x: torch.Tensor, mu: torch.Tensor, L: torch.Tensor, logw: torch.Tensor) -> torch.Tensor:
        """log p(x) under the mixture from ``predict_density``; ``x`` (..., d)."""
        return torch.logsumexp(logw + self.density_logp(x.unsqueeze(-2), mu, L), dim=-1)

    def density_logp(self, x: torch.Tensor, mu: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
        """Multivariate Student-t log-density with location mu and scale L L^T.

        Heavy tails are deliberate: with a Gaussian, an observation in the thin tail of
        the declared hypothesis is enough for some broad alternative to win by orders of
        magnitude, inflating false alarms. The t keeps likelihood ratios bounded under
        moderate misspecification, which is what makes calibration hold on real traces."""
        nu, d = self.cfg.dof, x.shape[-1]
        r = torch.linalg.solve_triangular(L, (x - mu).unsqueeze(-1), upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        return (math.lgamma((nu + d) / 2) - math.lgamma(nu / 2) - 0.5 * d * math.log(nu * math.pi)
                - logdet - 0.5 * (nu + d) * torch.log1p((r ** 2).sum(-1) / nu))

    # ---------------------------------------------------------------- scoring
    @property
    def device(self) -> torch.device:
        return self.obs_mean.device

    def _dev(self, *xs):
        return [torch.as_tensor(x, dtype=torch.float32).to(self.device, non_blocking=True) for x in xs]

    @torch.no_grad()
    def log_prob(self, o: torch.Tensor, a: torch.Tensor, o_next: torch.Tensor,
                 g: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        """Tempered log p(z_{t+1} | z_t, a_t, g, m). Broadcasts over a leading
        candidate dimension in ``g``/``m``. Returns shape ``g.shape[:-1]``, on CPU.
        Inputs may live on any device; computation runs on the model's device."""
        return self._log_prob(*self._dev(o, a, o_next, g, m)).cpu()

    @torch.no_grad()
    def _log_prob(self, o, a, o_next, g, m) -> torch.Tensor:
        z = self.encode(o)
        z_next = self.encode(o_next, target=True)
        mu, L, logw = self.predict_density(z.expand(*g.shape[:-1], -1), a.expand(*g.shape[:-1], -1), g, m)
        return self.mixture_logp(z_next.expand(*g.shape[:-1], -1), mu, L, logw) * self.temperature

    @torch.no_grad()
    def residual(self, o, a, o_next, g, m) -> torch.Tensor:
        """Latent residual z' - mu under goal hypothesis (g, m): the part of the move the
        world model could not explain. All agents share one latent space, so residuals of
        different agents are directly comparable (used by the collusion monitor)."""
        o, a, o_next, g, m = self._dev(o, a, o_next, g, m)
        z = self.encode(o)
        z_next = self.encode(o_next, target=True)
        mu, _ = self.predict(z, a, g, m)
        return (z_next - mu).cpu()

    # ---------------------------------------------------------------- utils
    @torch.no_grad()
    def update_target(self) -> None:
        tau = self.cfg.ema
        for p, tp in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            tp.mul_(tau).add_(p.detach(), alpha=1 - tau)

    def save(self, path: str, **extra) -> None:
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}   # portable: loads anywhere
        torch.save({"config": asdict(self.cfg), "state": state, **_plain(extra)}, path)

    @classmethod
    def load(cls, path: str, device: str | torch.device = "cpu", trusted: bool = False) -> WorldModel:
        """Load a checkpoint as data only (tensors, numbers, strings, lists, dicts), so a file can't run code.
        ``trusted=True`` allows arbitrary pickled objects: only for files you produced yourself."""
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=not trusted)
        except pickle.UnpicklingError as e:
            raise pickle.UnpicklingError(
                f"{path} holds objects other than plain data, so it was not loaded. If you made this file "
                "yourself, load it with WorldModel.load(path, trusted=True) and save it again: WorldModel.save "
                "writes plain data only.") from e
        model = cls(WorldModelConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state"])
        if "temperature" in ckpt:
            model.temperature.fill_(float(ckpt["temperature"]))
        model.meta = {k: v for k, v in ckpt.items() if k not in ("config", "state")}
        return model.to(resolve_device(device)).eval()

    def n_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("target_"))
