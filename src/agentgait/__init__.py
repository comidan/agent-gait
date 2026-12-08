"""GAIT — Goal-conditioned Agent Intent Testing.

"An agent can fabricate what it declares. It cannot fabricate how it moves."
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
    "MixtureEProcess",
    "NegotiationAdapter",
    "NegotiationGuard",
    "OfferGuard",
    "OfferSchema",
    "OfferTracker",
    "ProbeResult",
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
    "train_world_model",
]
