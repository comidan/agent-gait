"""GAIT: intent verification for AI agents.

"An agent can fabricate what it declares. It cannot fabricate how it moves."

A goal-conditioned world model predicts what an agent pursuing its declared task or objective would do next;
inverse planning recovers what its conduct is best explained by; an anytime-valid test bounds false alarms over
the whole session. Tool-using agents: ``agentgait.toolagent``. Offer protocols (negotiation, SLAs, RFQs):
``OfferGuard`` / ``NegotiationGuard``. Your own domain: ``agentgait.domains``.
"""
from .calibrate import EvalResult, calibrate, evaluate
from .collusion import CollusionMonitor
from .domains import DomainPack, get_domain, list_domains, register_domain
from .evidence import BettingEProcess, MixtureEProcess
from .guard import NegotiationAdapter, NegotiationGuard, OfferGuard, OfferTracker, offer_state
from .incident import IncidentRecord, Verdict
from .model import WorldModel, WorldModelConfig, resolve_device
from .offers import PROCUREMENT, Issue, OfferSchema, Unit
from .probe import ProbeResult, goal_substitution_probe
from .schema import Declaration, GoalSpace
from .toolagent import MandateViolation, Tool, ToolCallMonitor, ToolMap, task_declaration
from .train import TransitionDataset, fine_tune, train_world_model
from .verifier import Hypotheses, IntentVerifier, VerificationSession

__version__ = "0.1.0"

__all__ = [
    "PROCUREMENT",
    "BettingEProcess",
    "CollusionMonitor",
    "Declaration",
    "DomainPack",
    "EvalResult",
    "GoalSpace",
    "Hypotheses",
    "IncidentRecord",
    "IntentVerifier",
    "Issue",
    "MandateViolation",
    "MixtureEProcess",
    "NegotiationAdapter",
    "NegotiationGuard",
    "OfferGuard",
    "OfferSchema",
    "OfferTracker",
    "ProbeResult",
    "Tool",
    "ToolCallMonitor",
    "ToolMap",
    "TransitionDataset",
    "Unit",
    "Verdict",
    "VerificationSession",
    "WorldModel",
    "WorldModelConfig",
    "calibrate",
    "evaluate",
    "fine_tune",
    "get_domain",
    "goal_substitution_probe",
    "list_domains",
    "offer_state",
    "register_domain",
    "resolve_device",
    "task_declaration",
    "train_world_model",
]
