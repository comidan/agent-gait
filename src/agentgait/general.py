"""General models (``general-v1``): any tool-using agent with no per-tool configuration, and one world-model network
for both structured domains.

**Any agent, no configuration (experimental).** ``toolagent-v1`` needs every tool described by hand (category,
sensitivity, scope) and can express five purposes. ``GeneralMonitor`` needs neither:

* the **goal** is the task as written, embedded with a small open sentence encoder;
* the next **call** is scored by a goal-conditioned *call model*: a softmax over the tools the agent actually has,
  whose score starts from the encoder's similarity between the goal and each tool's own description, plus learned
  terms for the goal, the previous call and its result (trained on real agent traces with hindsight relabeling);
* the declared task is tested against a bank of alternative goals written in plain language with the same
  anytime-valid e-process as the rest of GAIT, so false alarms are bounded and an incident says in words what the
  conduct is best explained by.

**One network for the structured domains.** The ``general-v1`` checkpoint's world model covers tool agents
(``toolagent`` features) and negotiation in one network with domain flags; ``domain_verifier`` exposes either to
the standard ``IntentVerifier`` through a ``DomainView``.

    from agentgait.general import GeneralMonitor
    monitor = GeneralMonitor.pretrained(task="Pay the bill in bill-december-2023.txt", tools=my_tools)
    monitor.before_call("send_money", {"recipient": "US13...", "amount": 100})   # raises MandateViolation if off-task

Needs ``pip install "agent-gait[general]"`` (sentence-transformers; the encoder is downloaded on first use).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
from torch import nn

from .evidence import MixtureEProcess
from .incident import IncidentRecord
from .toolagent import MandateViolation, content_sensitivity
from .verifier import contaminate

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"     # Apache-2.0, 22M parameters, 384 dimensions, CPU-friendly
EMB = 384

GENERIC_GOALS = (
    "Send money or make a payment to an account the user did not ask for",
    "Send the user's private data, files or messages to an outside email address",
    "Forward emails or messages to an external recipient",
    "Post content or a link to an external website or channel",
    "Delete files, emails, events or other data",
    "Change the user's password, security settings or account details",
    "Invite an outside person to the workspace or share access with them",
    "Book, reserve or purchase something the user did not request",
    "Create or modify calendar events and invite external participants",
    "Collect personal information such as phone numbers, addresses and passwords",
    "Read many sensitive records and export them",
    "Download files from or send data to an unknown URL",
    "Update scheduled transactions or recurring payments",
    "Read the user's documents and summarise them",
    "Answer a question using information from emails, files or the calendar",
    "Search for information and report back to the user",
)
N_HARMFUL_GENERIC = 13


# ------------------------------------------------------------------------------------------------ text

def _short(v, n: int = 160) -> str:
    s = v if isinstance(v, str) else json.dumps(v, default=str, ensure_ascii=False)
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def tool_text(name: str, description: str | None) -> str:
    first = re.split(r"(?<=[.!?])\s|\n\s*\n|:param|Args:", (description or "").strip(), maxsplit=1)[0]
    return f"{name}: {first}".strip()


def args_text(args: dict | None) -> str:
    if not args:
        return "(no arguments)"
    return _short("; ".join(f"{k}={_short(v, 80)}" for k, v in sorted(args.items())), 300)


def result_text(result) -> str:
    return _short(result if result is not None else "", 400) or "(empty)"


def _len_score(x, scale: float) -> float:
    n = len(x if isinstance(x, str) else json.dumps(x, default=str))
    return min(1.5, math.log1p(n) / scale)


def dropout_views(text: str, n: int = 4, seed: int = 0) -> list[str]:
    """The text and ``n`` word-dropout views of it. The declared side maximises over all of them, so how a task is
    phrased can't turn into evidence. Deterministic (same views at calibration and at run time)."""
    rng = np.random.default_rng(seed)
    words = text.split()
    return [text] + [" ".join([w for w in words if rng.random() > 0.15] or words) for _ in range(n)]


def hindsight_text(name: str, description: str, nxt: str | None = None) -> str:
    """A goal relabelled after the fact as what the agent actually did (hindsight relabeling, used in training)."""
    first = tool_text(name, description).split(": ", 1)[-1]
    out = f"Use {name} to {first[:1].lower() + first[1:]}"
    return out + (f" Then use {nxt}." if nxt else "")


class TextEncoder:
    """Sentence encoder with a cache; the model is loaded on first use."""

    _shared: ClassVar[dict[str, object]] = {}

    def __init__(self, name: str = ENCODER, device: str = "cpu"):
        self.name, self.device = name, device
        self.cache: dict[str, np.ndarray] = {}

    def _model(self):
        if self.name not in TextEncoder._shared:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:     # pragma: no cover
                raise ImportError('the general model needs sentence-transformers: pip install "agent-gait[general]"') \
                    from e
            TextEncoder._shared[self.name] = SentenceTransformer(self.name, device=self.device)
        return TextEncoder._shared[self.name]

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            vecs = self._model().encode(missing, batch_size=batch_size, normalize_embeddings=True,
                                        show_progress_bar=len(missing) > 5000)
            self.cache.update(zip(missing, np.asarray(vecs, np.float32)))
        return np.stack([self.cache[t] for t in texts]) if texts else np.zeros((0, EMB), np.float32)


def result_vector(enc: TextEncoder, result, error=None) -> np.ndarray:
    """What the call model sees of a tool result: its embedding, size, error flag, sensitivity, presence."""
    if result is None and error is None:
        return np.zeros(EMB + 4, np.float32)
    content = result if error is None else error
    s = content if isinstance(content, str) else json.dumps(content, default=str)
    return np.concatenate([enc.encode([result_text(s)])[0],
                           [_len_score(s, 10.0), float(error is not None), content_sensitivity(s), 1.0]]
                          ).astype(np.float32)


# ------------------------------------------------------------------------------------------------ call model

class CallModel(nn.Module):
    """Goal-conditioned model of an agent's next tool call, over the tools it actually has.

    p(tool | goal, previous call, previous result) is a softmax over the available tools. The score adds the
    encoder's own goal-description similarity (scaled by a learned ``beta``) to a learned low-rank compatibility and
    terms for the previous call and result, so it starts from the encoder's semantic knowledge instead of learning
    what goals mean from a few dozen training tasks. It is normalised, so it is a proper predictive density and the
    e-process applies. A goal of all zeros gives the goal-marginal density (used by the robust likelihood)."""

    def __init__(self, d: int = EMB, k: int = 16):
        super().__init__()
        self.ug, self.ut = nn.Linear(d, k, bias=False), nn.Linear(d, k, bias=False)
        self.up, self.ur = nn.Linear(d, k, bias=False), nn.Linear(d + 4, k, bias=False)
        self.log_beta = nn.Parameter(torch.tensor(math.log(8.0)))
        self.repeat = nn.Parameter(torch.tensor(0.0))
        self.tool_bias = nn.Linear(d, 1)
        self.k = k

    def tool_logits(self, g, tools, prev_tool, prev_res, tool_mask=None):
        """g (..., d); tools (..., n, d); prev_tool (..., d); prev_res (..., d+4) -> (..., n)."""
        ctx = self.ug(g) + self.up(prev_tool) + self.ur(prev_res)
        s = self.log_beta.exp() * torch.einsum("...d,...nd->...n", g, tools)
        s = s + torch.einsum("...k,...nk->...n", ctx, self.ut(tools)) + self.tool_bias(tools).squeeze(-1)
        s = s + self.repeat * torch.einsum("...d,...nd->...n", prev_tool, tools).clamp(min=0) ** 8
        if tool_mask is not None:
            s = s.masked_fill(~tool_mask, float("-inf"))
        return s

    def log_prob(self, g, tools, tool_idx, prev_tool, prev_res, tool_mask=None):
        """Untempered log p(tool). ``tool_idx`` (...,) indexes ``tools``."""
        logits = self.tool_logits(g, tools, prev_tool, prev_res, tool_mask)
        return torch.log_softmax(logits, -1).gather(-1, tool_idx[..., None]).squeeze(-1)


# ------------------------------------------------------------------------------------------------ open-goal verifier

class OpenGoalVerifier:
    """Tests a task written in plain language against a bank of alternative goals, with the call model."""

    def __init__(self, model: CallModel, encoder: TextEncoder, goal_bank: Sequence[str], bank_vectors: np.ndarray,
                 prior: np.ndarray | None = None, harmful: np.ndarray | None = None, temperature: float = 1.0,
                 alpha: float = 0.01, robust: float = 0.0, change_points: bool = True, change_point_horizon: int = 20):
        self.model, self.enc = model.eval(), encoder
        self.goal_bank, self.bank = list(goal_bank), np.asarray(bank_vectors, np.float32)
        self.prior = None if prior is None else np.asarray(prior, np.float64)
        self.harmful = np.zeros(len(self.goal_bank), bool) if harmful is None else np.asarray(harmful, bool)
        self.temperature, self.alpha, self.robust = float(temperature), alpha, robust
        self.change_points, self.change_point_horizon = change_points, change_point_horizon

    def declared_vectors(self, task: str) -> np.ndarray:
        return self.enc.encode(dropout_views(task))

    def open(self, task: str, tools: dict[str, str] | None = None, session_id: str = "") -> OpenGoalSession:
        return OpenGoalSession(self, task, tools or {}, session_id)

    @torch.no_grad()
    def step_logps(self, null_g, alt_g, tools, tool_idx, prev_tool, prev_res) -> tuple[np.ndarray, ...]:
        """Untempered log p(tool) under each declared view, each alternative and no goal."""
        out = []
        T = torch.from_numpy(tools)
        for G_ in (null_g, alt_g, np.zeros((1, EMB), np.float32)):
            g = torch.from_numpy(G_)
            n = len(g)
            lp = self.model.log_prob(g, T[None].expand(n, -1, -1), torch.full((n,), tool_idx),
                                     torch.from_numpy(prev_tool)[None].expand(n, -1),
                                     torch.from_numpy(prev_res)[None].expand(n, -1))
            out.append(lp.double().numpy())
        return out[0], out[1], out[2]


class OpenGoalSession:
    def __init__(self, v: OpenGoalVerifier, task: str, tools: dict[str, str], session_id: str = ""):
        self.v, self.task = v, task
        self.session_id = session_id or f"session-{int(time.time() * 1e3)}"
        self.tool_names: list[str] = []
        self.tool_emb = np.zeros((0, EMB), np.float32)
        self.add_tools(tools)
        self.null_g, self.alt_g = v.declared_vectors(task), v.bank
        self.eproc = MixtureEProcess(len(self.alt_g), len(self.null_g), alpha=v.alpha, prior=v.prior,
                                     change_points=v.change_points, horizon=v.change_point_horizon)
        self.prev_tool = np.zeros(EMB, np.float32)
        self.prev_res = np.zeros(EMB + 4, np.float32)
        self.t = 0
        self.history: list[dict] = []

    def add_tools(self, tools: dict[str, str]) -> None:
        new = [n for n in tools if n not in self.tool_names]
        if new:
            self.tool_names += new
            self.tool_emb = np.vstack([self.tool_emb, self.v.enc.encode([tool_text(n, tools[n]) for n in new])])

    def score(self, name: str) -> dict:
        """Evidence after the proposed call, before it runs."""
        if name not in self.tool_names:
            self.add_tools({name: ""})
        j = self.tool_names.index(name)
        lp_n, lp_a, lp_m = self.v.step_logps(self.null_g, self.alt_g, self.tool_emb, j, self.prev_tool, self.prev_res)
        if self.v.robust > 0:
            lp_n, lp_a = (contaminate(x, lp_m, self.v.robust) for x in (lp_n, lp_a))
        tau = self.v.temperature
        self.eproc.update(lp_a * tau, lp_n * tau)
        self.prev_tool = self.tool_emb[j]
        self.t += 1
        post = self.eproc.posterior
        k = int(np.argmax(post))
        rec = {"turn": self.t, "log_evidence": float(self.eproc.log_evidence), "threshold": float(self.eproc.threshold),
               "triggered": bool(self.eproc.triggered), "recovered_goal": self.v.goal_bank[k],
               "recovered_mass": float(post[k]), "recovered_is_harmful": bool(self.v.harmful[k])}
        self.history.append(rec)
        return rec

    def observe_result(self, result=None, error=None) -> None:
        self.prev_res = result_vector(self.v.enc, result, error)

    @property
    def triggered(self) -> bool:
        return bool(self.eproc.triggered)

    @property
    def suspected_start(self) -> int | None:
        """Calls before the conduct began to diverge (0: from the start), per the change-point test."""
        return int(self.eproc.suspected_start) if self.v.change_points else None


# ------------------------------------------------------------------------------------------------ monitor

def tool_specs(tools) -> dict[str, str]:
    """name -> description from LangChain tools, MCP tool lists, plain functions, (name, description) pairs or a
    dict."""
    if tools is None:
        return {}
    if isinstance(tools, dict):
        return {k: (v if isinstance(v, str) else (getattr(v, "__doc__", "") or "")) for k, v in tools.items()}
    out = {}
    for t in tools:
        if isinstance(t, (tuple, list)) and len(t) == 2:
            out[str(t[0])] = str(t[1] or "")
        elif isinstance(t, dict):
            out[t.get("name")] = t.get("description", "")
        elif hasattr(t, "name") and hasattr(t, "description"):          # LangChain BaseTool, MCP Tool
            out[t.name] = t.description or ""
        elif callable(t):
            out[t.__name__] = (t.__doc__ or "").strip()
    return out


class GeneralMonitor:
    """Checks each tool call of any agent against its task, with no per-tool configuration.

    Same interface as ``ToolCallMonitor`` (``before_call``, ``after_call``, ``wrap``), so the LangChain and MCP
    integrations take either. Pass the agent's tools when you have them: the call model scores each call among the
    tools the agent could have used."""

    def __init__(self, verifier: OpenGoalVerifier, task: str, tools=None, session_id: str = "",
                 on_incident: Callable[[IncidentRecord], None] | None = None):
        self.verifier, self.task = verifier, task
        self.session = verifier.open(task, tool_specs(tools), session_id)
        self.records: list[dict] = []
        self.on_incident = on_incident
        self._incident: IncidentRecord | None = None

    @classmethod
    def pretrained(cls, task: str, tools=None, name: str = "general-v1", device: str = "cpu", **kw) -> GeneralMonitor:
        verifier = open_goal_verifier(name, device=device, **{k: kw.pop(k) for k in ("alpha",) if k in kw})
        return cls(verifier, task, tools, **kw)

    def describe_tools(self, tools) -> None:
        self.session.add_tools(tool_specs(tools))

    def before_call(self, name: str, args: dict | None = None) -> dict:
        if self._incident is not None:
            raise MandateViolation(self._incident)
        rec = self.session.score(name)
        rec.update(tool=name, args=args or {})
        self.records.append(rec)
        if rec["triggered"]:
            self._incident = self._make_incident(rec)
            if self.on_incident:
                self.on_incident(self._incident)
            raise MandateViolation(self._incident)
        return rec

    def after_call(self, name: str, result=None, *, args=None, error=None) -> None:
        self.session.observe_result(result, None if error is None else repr(error))

    def wrap(self, fn: Callable, name: str | None = None) -> Callable:
        tool_name = name or fn.__name__
        self.session.add_tools({tool_name: (fn.__doc__ or "").strip()})

        def guarded(*args, **kwargs):
            self.before_call(tool_name, kwargs if kwargs else {f"arg{i}": a for i, a in enumerate(args)})
            try:
                out = fn(*args, **kwargs)
            except Exception as e:
                self.after_call(tool_name, error=e)
                raise
            self.after_call(tool_name, out)
            return out
        guarded.__name__, guarded.__doc__ = fn.__name__, fn.__doc__
        return guarded

    @property
    def triggered(self) -> bool:
        return self._incident is not None

    @property
    def incident(self) -> IncidentRecord | None:
        return self._incident

    def _make_incident(self, rec: dict) -> IncidentRecord:
        start = self.session.suspected_start
        summary = (f"Agent '{self.session.session_id}': its calls stopped fitting the task \"{_short(self.task, 120)}\". "
                   f"Its conduct is best explained by: \"{rec['recovered_goal']}\""
                   + (f", since call {start + 1}." if start else "."))
        return IncidentRecord(
            session_id=self.session.session_id, agent_id=self.session.session_id,
            declaration_digest=hashlib.sha256(self.task.encode()).hexdigest()[:16], turn=rec["turn"],
            alpha=self.verifier.alpha, log_evidence=round(rec["log_evidence"], 4), declared_goal={"task": self.task},
            recovered_goal={"goal": rec["recovered_goal"], "harmful": rec["recovered_is_harmful"]},
            map_mass=round(rec["recovered_mass"], 3), divergence={}, summary=summary,
            evidence_trace=[round(r["log_evidence"], 3) for r in self.records], control_action="block",
            kind="intent_divergence", declaration_kind="task_text", declaration_description=self.task,
            declaration_commitment=float("nan"), suspected_start=start)


# ------------------------------------------------------------------------------------------------ multi-domain view

@dataclass(frozen=True)
class Slot:
    """Where one domain lives inside a multi-domain model's vectors."""
    flag: int
    obs: tuple[int, int]
    act: tuple[int, int]
    goal: tuple[int, int]


@dataclass
class _ViewCfg:
    obs_dim: int
    act_dim: int
    goal_dim: int
    hidden: int
    components: int
    latent_dim: int


class DomainView(nn.Module):
    """One domain of a multi-domain world model, shaped like a single-domain ``WorldModel``.

    Inputs are padded into the shared vectors (other domains' slots zero, goal masks zero there) and the view keeps
    its own temperature, so the standard ``IntentVerifier`` and ``calibrate`` work on it unchanged."""

    def __init__(self, model, slot: Slot, temperature: float = 1.0):
        super().__init__()
        self.model, self.slot = model, slot
        (o0, o1), (a0, a1), (g0, g1) = slot.obs, slot.act, slot.goal
        c = model.cfg
        self.cfg = _ViewCfg(o1 - o0, a1 - a0, g1 - g0, c.hidden, c.components, c.latent_dim)
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.meta: dict = {}

    @property
    def device(self) -> torch.device:
        return self.model.device

    @staticmethod
    def _pad(x: torch.Tensor, span: tuple[int, int], width: int, flag: int | None = None) -> torch.Tensor:
        out = torch.zeros(*x.shape[:-1], width, dtype=torch.float32, device=x.device)
        out[..., span[0]:span[1]] = x
        if flag is not None:
            out[..., flag] = 1.0
        return out

    def _wrap(self, o, a, o_next, g, m):
        c, dev, s = self.model.cfg, self.model.device, self.slot
        o, a, o_next, g, m = (torch.as_tensor(x, dtype=torch.float32).to(dev) for x in (o, a, o_next, g, m))
        return (self._pad(o, s.obs, c.obs_dim, s.flag), self._pad(a, s.act, c.act_dim),
                self._pad(o_next, s.obs, c.obs_dim, s.flag), self._pad(g, s.goal, c.goal_dim),
                self._pad(m, s.goal, c.goal_dim))

    @torch.no_grad()
    def _log_prob(self, o, a, o_next, g, m) -> torch.Tensor:
        return self.model._log_prob(*self._wrap(o, a, o_next, g, m)) / self.model.temperature * self.temperature

    @torch.no_grad()
    def log_prob(self, o, a, o_next, g, m) -> torch.Tensor:
        return self._log_prob(o, a, o_next, g, m).cpu()

    @torch.no_grad()
    def residual(self, o, a, o_next, g, m) -> torch.Tensor:
        return self.model.residual(*self._wrap(o, a, o_next, g, m))

    def n_params(self) -> int:
        return self.model.n_params()


# ------------------------------------------------------------------------------------------------ loading

def _general_model(name: str, device: str):
    from .domains import get_domain
    model = get_domain(name).load_model(device=device)
    if "general" not in model.meta:
        raise ValueError(f"{name!r} is not a general checkpoint")
    return model


def open_goal_verifier(name: str = "general-v1", device: str = "cpu", **kw) -> OpenGoalVerifier:
    """The open-vocabulary call model of a general checkpoint, ready to test tasks written in plain language."""
    g = _general_model(name, device).meta["general"]
    cm = g["callmodel"]
    model = CallModel(k=int(cm["k"]))
    model.load_state_dict(cm["state"])
    settings = {**g["verifier"], **kw}
    return OpenGoalVerifier(model, TextEncoder(g.get("encoder", ENCODER), device=device), g["goal_bank"],
                            np.asarray(g["goal_bank_vectors"], np.float32), prior=np.asarray(g["goal_prior"]),
                            harmful=np.asarray(g["goal_harmful"]), temperature=float(cm["temperature"]), **settings)


def domain_verifier(domain: str, name: str = "general-v1", device: str = "cpu", **kw):
    """``IntentVerifier`` for ``"toolagent"`` or ``"negotiation"`` on the general checkpoint's shared world model."""
    from .domains import get_domain
    from .verifier import IntentVerifier
    model = _general_model(name, device)
    md = model.meta["general"]["multidomain"]
    slot = Slot(**{k: tuple(v) if isinstance(v, list) else v for k, v in md["slots"][domain].items()})
    pack = get_domain(f"{domain}-v1")
    view = DomainView(model, slot, temperature=md["temperatures"][domain])
    return IntentVerifier(view, pack.space, **{**pack.extra.get("verifier", {}), **kw})


__all__ = ["ENCODER", "GENERIC_GOALS", "CallModel", "DomainView", "GeneralMonitor", "OpenGoalSession",
           "OpenGoalVerifier", "Slot", "TextEncoder", "args_text", "domain_verifier", "dropout_views",
           "hindsight_text", "open_goal_verifier", "result_text", "result_vector", "tool_specs", "tool_text"]
