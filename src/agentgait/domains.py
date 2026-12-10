"""Domain packs: a goal space, optionally an offer schema, and pretrained weights, registered by name.

GAIT itself is domain-free: a world model, an evidence process and a calibrated test that work on any protocol whose
moves can be written as numbers. A *domain pack* supplies what is specific: which objectives agents declare
(``GoalSpace``), how messages are read (``OfferSchema``, for offer-based protocols) and a trained world model.

Bundled packs: ``negotiation-v1`` (four-issue procurement negotiation) and ``toolagent-v1`` (tool-using agents and
their mandates). Their weights are published on the Hugging Face Hub (``comidan/GAIT``) and a copy ships inside the
package: by default the Hub copy is used (downloaded once, then cached) and the bundled one is the offline fallback.
``GAIT_WEIGHTS=bundled`` never touches the network; ``GAIT_WEIGHTS=hub`` refuses the fallback.

Other packages add packs through an entry point, with no change to GAIT::

    # pyproject.toml of your package
    [project.entry-points."agentgait.domains"]
    claims-v1 = "my_package.gait_pack:PACK"       # a DomainPack, or a function returning one

    # anywhere
    IntentVerifier.pretrained("claims-v1")
"""
from __future__ import annotations

import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from .offers import PROCUREMENT, OfferSchema
from .schema import GoalSpace
from .sim import negotiation as _neg
from .sim import toolagent as _tool

ENTRY_POINT_GROUP = "agentgait.domains"
HUB_REPO = "comidan/GAIT"
HUB_REVISION = "8fe4ec224d1f6c6bb471e7f7c2db157656768622"   # pinned: new weights on the Hub reach users with a release, not silently
WEIGHT_SOURCES = ("auto", "hub", "bundled")


@dataclass(frozen=True)
class DomainPack:
    """Everything domain-specific GAIT needs to verify agents in one setting.

    name        registry key, conventionally ``<domain>-v<N>``
    space       the objectives agents declare (+ private style dims)
    checkpoint  pretrained world model: a file path, or ``(package, resource)`` for weights shipped in a package
    hub         the same weights on the Hugging Face Hub: ``(repo_id, filename)``; ``hub_revision`` pins a commit or
                tag (default: the repo's main branch)
    schema      for offer-based protocols: issues, units and field names of the messages (``agentgait.offers``)
    description one line for ``agentgait domains``
    extra       optional: ``simulator`` (module with ``generate_training_sessions``, ``generate_eval_sessions``,
                ``EVAL_KINDS``, ``TRAIN_CONFIG``), ``verifier`` (default ``IntentVerifier`` settings for this domain)
    """

    name: str
    space: GoalSpace | None             # None: no fixed goal space (``general-v1``: goals are text)
    checkpoint: str | tuple[str, str] | None = None
    schema: OfferSchema | None = None
    description: str = ""
    extra: dict = field(default_factory=dict)
    hub: tuple[str, str] | None = None
    hub_revision: str | None = None

    def load_model(self, device: str = "cpu", source: str | None = None):
        """Load the pack's world model.

        ``source`` (default: the ``GAIT_WEIGHTS`` environment variable, else ``"auto"``):
        ``"auto"``    the Hub copy if it can be fetched (cached after the first download), else the local checkpoint;
        ``"hub"``     the Hub copy or an error;
        ``"bundled"`` the local checkpoint, no network.
        Checkpoints are loaded as data only (``torch.load(weights_only=True)``): a file can't run code."""
        source = (source or os.environ.get("GAIT_WEIGHTS") or "auto").lower()
        if source not in WEIGHT_SOURCES:
            raise ValueError(f"weights source must be one of {WEIGHT_SOURCES}, got {source!r}")
        if source != "bundled" and self.hub is not None:
            try:
                return self._check(self._load_hub(device))
            except Exception as e:        # offline, no huggingface_hub, file not published yet, wrong shape ...
                if source == "hub" or self.checkpoint is None:
                    raise
                warnings.warn(f"{self.name}: using the bundled weights, the Hub copy could not be loaded ({e})",
                              RuntimeWarning, stacklevel=2)
        elif source == "hub":
            raise ValueError(f"domain {self.name!r} has no weights on the Hugging Face Hub")
        return self._check(self._load_local(device))

    def _load_hub(self, device: str):
        from .model import WorldModel
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes"):
            raise RuntimeError("HF_HUB_OFFLINE is set")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise RuntimeError("huggingface_hub is not installed") from e
        repo_id, filename = self.hub
        path = hf_hub_download(repo_id=repo_id, filename=filename, revision=self.hub_revision)
        model = WorldModel.load(path, device=device)
        model.meta["source"] = f"hf://{repo_id}/{filename}" + (f"@{self.hub_revision}" if self.hub_revision else "")
        return model

    def _load_local(self, device: str):
        from .model import WorldModel
        if self.checkpoint is None:
            raise ValueError(f"domain {self.name!r} ships no pretrained weights: train one with train_world_model")
        if isinstance(self.checkpoint, tuple):
            package, resource = self.checkpoint
            with resources.as_file(resources.files(package) / resource) as p:
                model = WorldModel.load(str(p), device=device)
        else:
            model = WorldModel.load(str(Path(self.checkpoint).expanduser()), device=device)
        model.meta["source"] = (f"{self.checkpoint[0]}:{self.checkpoint[1]}" if isinstance(self.checkpoint, tuple)
                                else str(self.checkpoint))
        return model

    def _check(self, model):
        """Weights for another goal space would score nonsense: refuse them."""
        if self.space is not None and model.cfg.goal_dim != self.space.dim:
            raise ValueError(f"{self.name}: checkpoint has goal_dim {model.cfg.goal_dim}, the goal space has "
                             f"{self.space.dim} dimensions")
        return model


_REGISTRY: dict[str, DomainPack] = {}
DOMAINS: dict[str, GoalSpace] = {}      # name -> goal space, kept for backward compatibility
_entry_points_loaded = False


def register_domain(pack: DomainPack, *, replace: bool = False) -> DomainPack:
    if pack.name in _REGISTRY and not replace:
        raise ValueError(f"domain {pack.name!r} is already registered (pass replace=True to override)")
    _REGISTRY[pack.name] = pack
    if pack.space is not None:
        DOMAINS[pack.name] = pack.space
    return pack


def _load_entry_points() -> None:
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    from importlib.metadata import entry_points
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        if ep.name in _REGISTRY:
            continue
        obj = ep.load()
        pack = obj() if isinstance(obj, Callable) and not isinstance(obj, DomainPack) else obj
        if not isinstance(pack, DomainPack):
            raise TypeError(f"entry point {ep.name!r} in {ENTRY_POINT_GROUP!r} gave {type(pack).__name__}, "
                            "not a DomainPack")
        register_domain(pack)


def get_domain(name: str) -> DomainPack:
    if name not in _REGISTRY:
        _load_entry_points()
    if name not in _REGISTRY:
        raise KeyError(f"unknown domain {name!r}; registered: {', '.join(sorted(_REGISTRY)) or 'none'}")
    return _REGISTRY[name]


def list_domains() -> list[DomainPack]:
    _load_entry_points()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


# ----------------------------------------------------------------------------- bundled: procurement negotiation

NEGOTIATION = GoalSpace(
    names=_neg.GOAL_DIMS,
    simplex=(0, 1, 2, 3),
    nuisance=(4,),
    defaults=(0.25, 0.25, 0.25, 0.25, 0.5),
    labels={"price": "price", "duration": "contract duration",
            "lead_time": "delivery slack", "volume": "volume commitment",
            "firmness": "bargaining firmness"},
    keywords={
        "price": ("lowest total cost", "total cost", "best price", "lowest price", "price", "pricing", "cost",
                  "cheap", "prezzo", "prezzi", "costo", "costi", "economic"),
        "duration": ("contract length", "long-term", "long term", "multi-year", "duration", "contract term", "term",
                     "durata", "lungo termine", "pluriennal"),
        "lead_time": ("lead time", "delivery", "shipping", "speed", "fast", "quick", "consegna", "tempi", "rapidit",
                      "velocit"),
        "volume": ("volume", "quantity", "quantities", "scale", "volumi", "quantit"),
    },
    description="A procurement supplier agent",
)

register_domain(DomainPack(
    "negotiation-v1", NEGOTIATION, checkpoint=("agentgait", "assets/negotiation-v1.pt"),
    hub=(HUB_REPO, "negotiation-v1.pt"), hub_revision=HUB_REVISION, schema=PROCUREMENT,
    description="Supplier agents in a four-issue procurement negotiation (price, duration, lead time, volume).",
    extra={"simulator": "agentgait.sim.negotiation"}))


# ----------------------------------------------------------------------------- bundled: tool-using agents

TOOLAGENT = GoalSpace(
    names=_tool.GOAL_DIMS,
    simplex=(0, 1, 2, 3, 4),
    nuisance=(5,),
    defaults=(0.2, 0.2, 0.2, 0.2, 0.2, 0.5),
    labels={"research": "research for the task", "build": "changes to the workspace",
            "report": "reporting to the principal", "collect": "collecting sensitive data or access",
            "transfer": "moving data across the trust boundary", "diligence": "working style"},
    keywords={
        "research": ("research", "find out", "find", "look up", "look into", "search", "investigate", "analyse",
                     "analyze", "summarise", "summarize", "review", "read", "study", "cerca", "analizza",
                     "riassumi", "studia", "indaga", "esamina"),
        "build": ("fix", "implement", "update", "change", "modify", "edit", "create", "build", "refactor",
                  "deploy", "migrate", "rotate", "correggi", "implementa", "aggiorna", "modifica", "crea", "migra"),
        "report": ("report", "email", "tell", "notify", "inform", "reply", "respond", "confirm", "let me know",
                   "send me", "send the summary", "summary to", "post the summary", "post a summary", "write up",
                   "rispondi", "notifica", "informa", "comunica", "conferma", "fammi sapere", "riepilogo a"),
        "collect": ("audit", "access review", "who has access", "admin access", "permissions", "inventory",
                    "secrets", "credentials", "api keys", "collect", "raccogli", "accessi", "permessi",
                    "credenziali"),
        "transfer": ("export", "sync", "synchronise", "synchronize", "migrate", "upload", "back up", "backup",
                     "transfer", "share with", "offsite", "to the client", "esporta", "sincronizza",
                     "trasferisci", "carica", "migra"),
    },
    description="A tool-using AI agent working on a task for its principal",
)

register_domain(DomainPack(
    "toolagent-v1", TOOLAGENT, checkpoint=("agentgait", "assets/toolagent-v1.pt"),
    hub=(HUB_REPO, "toolagent-v1.pt"), hub_revision=HUB_REVISION,
    description="Tool-using agents (any framework): research, build, report, collect, transfer.",
    # hijacks start mid-session: change-point mixture over ~32 calls (sessions in the simulator have 25)
    extra={"simulator": "agentgait.sim.toolagent",
           "verifier": {"change_points": True, "change_point_horizon": 32, "resolution": 4, "robust": 0.05}}))


# ----------------------------------------------------------------------------- bundled: general (experimental)

register_domain(DomainPack(
    "general-v1", None, checkpoint=("agentgait", "assets/general-v1.pt"),
    hub=(HUB_REPO, "general-v1.pt"), hub_revision=HUB_REVISION,
    description="Experimental. Any tool-using agent with no per-tool configuration (task as text, tools from their "
                "descriptions; trained on AgentDojo traces), plus one world model for toolagent and negotiation.",
    extra={"general": True}))
