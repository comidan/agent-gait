"""Verdicts and machine-readable incident records."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np


@dataclass
class Verdict:
    turn: int
    step_llr: float            # lambda_t
    log_evidence: float        # log Lambda_t
    threshold: float           # log(1/alpha)
    triggered: bool
    recovered_goal: dict       # posterior-mean g* over declared dims
    map_goal: dict             # argmax candidate
    map_mass: float            # posterior mass on the argmax candidate
    latency_ms: float

    @property
    def evidence(self) -> float:
        return float(np.exp(min(self.log_evidence, 700)))

    def __str__(self) -> str:
        bar = min(40, max(0, int(40 * self.log_evidence / self.threshold)))
        flag = "ALERT" if self.triggered else "ok"
        return (f"turn {self.turn:>3} | log Λ {self.log_evidence:+7.2f} / {self.threshold:.2f} "
                f"|{'█' * bar}{'·' * (40 - bar)}| {flag}")


@dataclass
class IncidentRecord:
    """Emitted on threshold breach. Carries g*, the recovered objective, so a human sees
    what the counterparty was actually optimising for (not just 'something is wrong')."""

    session_id: str
    agent_id: str
    declaration_digest: str
    turn: int
    alpha: float
    log_evidence: float
    declared_goal: dict
    recovered_goal: dict
    map_mass: float
    divergence: dict
    summary: str
    evidence_trace: list = field(default_factory=list)
    control_action: str = "halt"
    kind: str = "intent_divergence"                    # | "declaration_churn"
    declaration_kind: str = "weights"                  # weights | ranking | top | top_set | bounds | vague
    declaration_description: str = ""
    declaration_commitment: float = 1.0                # share of objectives the declaration rules out
    declaration_history: list = field(default_factory=list)
    distance_to_declared: float | None = None          # L1 from g* to the nearest objective the declaration allows
    suspected_start: int | None = None                 # change-point test: turn at which the conduct began to diverge
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    schema: str = "gait.incident/v2"

    def digest(self) -> str:
        body = {k: v for k, v in asdict(self).items()}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps({**asdict(self), "digest": self.digest()}, indent=indent)
