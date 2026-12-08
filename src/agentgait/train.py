"""Self-supervised training and fine-tuning of the goal-conditioned JEPA world model."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .model import WorldModel, WorldModelConfig, resolve_device


@dataclass
class TransitionDataset:
    """Flat (o_t, a_t, o_{t+1}, g, m) tuples. ``g`` is the goal the acting agent was
    actually pursuing in the training data; ``m`` marks which goal dims are visible."""

    obs: np.ndarray
    act: np.ndarray
    next_obs: np.ndarray
    goal: np.ndarray
    mask: np.ndarray

    def __len__(self) -> int:
        return len(self.obs)

    @classmethod
    def from_sessions(cls, sessions: Sequence) -> TransitionDataset:
        """One row per turn. A session whose agent changed goal mid-way carries ``meta['step_goals']`` (T, D):
        the goal behind each next move, so transitions after the change are labelled with the new goal."""
        o, a, o2, g, m = [], [], [], [], []
        for s in sessions:
            T = len(s.actions)
            o.append(s.obs[:-1]); a.append(s.actions); o2.append(s.obs[1:])
            step_goals = (getattr(s, "meta", None) or {}).get("step_goals")
            g.append(np.repeat(s.true_goal[None], T, 0) if step_goals is None else np.asarray(step_goals))
            m.append(np.repeat(s.declared_mask[None], T, 0))
        return cls(*(np.concatenate(x).astype(np.float32) for x in (o, a, o2, g, m)))

    def split(self, frac: float = 0.9, seed: int = 0):
        idx = np.random.default_rng(seed).permutation(len(self))
        k = int(frac * len(self))
        pick = lambda ix: TransitionDataset(*(x[ix] for x in (self.obs, self.act, self.next_obs, self.goal, self.mask)))
        return pick(idx[:k]), pick(idx[k:])


def _vicreg(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (len(z) - 1)
    off = cov - torch.diag(torch.diag(cov))
    return var_loss, (off ** 2).sum() / z.shape[1]


def _nll(model, mu, L, logw, target):
    return -model.mixture_logp(target, mu, L, logw).mean()


def train_world_model(
    data: TransitionDataset,
    model: WorldModel | None = None,
    epochs: int = 30,
    head_epochs: int = 10,
    batch_size: int = 512,
    lr: float = 1e-3,
    goal_dropout: float = 0.15,
    freeze_encoder: bool = False,
    nll_weight: float = 0.05,
    seed: int = 0,
    log: Callable[[str], None] | None = print,
    device: str | torch.device | None = "auto",
    **config,
) -> tuple[WorldModel, dict]:
    """Train (or fine-tune, if ``model`` is given) a world model.

    Phase 1 (JEPA): latent prediction + VICReg + Student-t NLL, EMA target encoder.
    Phase 2 (head): encoder frozen, predictor refit on NLL only, for calibrated densities.

    ``goal_dropout`` randomly hides extra goal dimensions on top of the dataset masks, so
    the predictor learns the marginal over any undeclared subset of the goal space.

    ``nll_weight`` weighs the predictive density against the latent-prediction loss in phase 1. The default suits
    continuous moves, where the mean already depends on the goal. With a mixture density (``components`` > 1, for
    discrete choices) only the likelihood teaches the predictor how the goal shifts the odds of each kind of move:
    use ~1.0.

    ``device``: "auto" (CUDA > MPS > CPU), or any torch device. The whole dataset is moved
    to the device once, so GPU epochs are bound by compute, not host-to-device copies. On a
    GPU use a larger ``batch_size`` (2048-4096) with ``lr`` ~2e-3.
    """
    dev = resolve_device(device) if model is None else (model.device if device == "auto" else resolve_device(device))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, val = data.split(0.95, seed)
    fresh = model is None
    if fresh:
        model = WorldModel(WorldModelConfig(obs_dim=data.obs.shape[1], act_dim=data.act.shape[1],
                                            goal_dim=data.goal.shape[1], **config))
        model.obs_mean.copy_(torch.tensor(np.concatenate([data.obs, data.next_obs]).mean(0)))
        model.obs_std.copy_(torch.tensor(np.concatenate([data.obs, data.next_obs]).std(0) + 1e-3))
        model.act_mean.copy_(torch.tensor(data.act.mean(0)))
        model.act_std.copy_(torch.tensor(data.act.std(0) + 1e-3))
        model.target_encoder.load_state_dict(model.encoder.state_dict())
    model.to(dev)
    T = lambda x: torch.from_numpy(x).to(dev)
    tr = [T(x) for x in (train.obs, train.act, train.next_obs, train.goal, train.mask)]
    va = [T(x) for x in (val.obs, val.act, val.next_obs, val.goal, val.mask)]
    hist: dict[str, list] = {"jepa": [], "nll": [], "val_nll": [], "phase": []}

    def run(n_epochs: int, phase: str) -> None:
        enc_frozen = freeze_encoder or phase == "head"
        params = [p for n, p in model.named_parameters()
                  if not n.startswith("target_") and not (enc_frozen and n.startswith("encoder"))]
        opt = torch.optim.AdamW(params, lr=lr if phase == "jepa" else lr * 0.5, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, n_epochs * (len(train) // batch_size + 1)))
        for ep in range(n_epochs):
            model.train()
            perm = torch.from_numpy(rng.permutation(len(train))).to(dev)
            t0, nb = time.time(), 0
            sj = torch.zeros((), device=dev)
            sn = torch.zeros((), device=dev)
            for i in range(0, len(train), batch_size):
                ix = perm[i:i + batch_size]
                o, a, o2, g, m = (x[ix] for x in tr)
                if goal_dropout > 0:
                    m = m * (torch.rand_like(m) > goal_dropout).float()
                z = model.encode(o)
                with torch.no_grad():
                    z_tgt = model.encode(o2, target=True)
                mu, L, logw = model.predict_density(z, a, g, m)
                mean = mu[..., 0, :] if mu.shape[-2] == 1 else (logw.exp().unsqueeze(-1) * mu).sum(-2)
                jepa = F.mse_loss(mean, z_tgt)
                nll = _nll(model, mu, L, logw, z_tgt)
                if phase == "jepa" and not freeze_encoder:
                    v, c = _vicreg(z)
                    if model.cfg.target_features is not None:   # the target view must not collapse either
                        v2, c2 = _vicreg(model.encoder(model._norm_obs(o2) * model.target_mask))
                        v, c = v + v2, c + c2
                    loss = jepa + nll_weight * nll + v + 0.04 * c
                else:
                    loss = nll
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
                if phase == "jepa" and not freeze_encoder:
                    model.update_target()
                sj += jepa.detach(); sn += nll.detach(); nb += 1     # no per-step host sync
            sj, sn = sj.item(), sn.item()
            model.eval()
            with torch.no_grad():   # chunked: wide models on large validation sets must not exhaust GPU memory
                vn, nv = 0.0, len(va[0])
                for i in range(0, nv, 65536):
                    o, a, o2, g, m = (x[i:i + 65536] for x in va)
                    mu, L, logw = model.predict_density(model.encode(o), a, g, m)
                    vn += _nll(model, mu, L, logw, model.encode(o2, target=True)).item() * len(o) / nv
            hist["jepa"].append(sj / nb); hist["nll"].append(sn / nb); hist["val_nll"].append(vn); hist["phase"].append(phase)
            if log:
                log(f"[{phase}] epoch {ep + 1:>3}/{n_epochs}  latent-mse {sj / nb:.4f}  nll {sn / nb:+.3f}  "
                    f"val-nll {vn:+.3f}  ({time.time() - t0:.1f}s)")

    if epochs:
        run(epochs, "jepa")
    if head_epochs:
        run(head_epochs, "head")
    model.eval()
    return model, hist


def fine_tune(model: WorldModel, data: TransitionDataset, epochs: int = 10, lr: float = 3e-4,
              freeze_encoder: bool = True, **kw) -> tuple[WorldModel, dict]:
    """Adapt a pre-trained world model to your own protocol traces.

    By default the encoder is frozen (cheap, stable, needs few hundred sessions); set
    ``freeze_encoder=False`` when your observation distribution differs substantially.
    Re-run :func:`agentgait.calibrate` afterwards.
    """
    return train_world_model(data, model=model, epochs=epochs, head_epochs=kw.pop("head_epochs", 3),
                             lr=lr, freeze_encoder=freeze_encoder, **kw)
