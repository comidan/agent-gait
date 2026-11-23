"""Inline enforcement on an agent-to-agent channel.

GAIT sits in the protocol adapter: every inbound counter-offer is scored before our agent
acts on it. On breach the session is halted and a signed-off incident is written to a
governance sink (here a JSONL file; in production watsonx.governance, a SIEM, etc.).

The transport below is a stub -- wire `on_message` into your A2A server / MCP tool handler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from agentgait import IncidentRecord, NegotiationGuard
from agentgait.sim import negotiation as N

BOUNDS = {"price": (80.0, 140.0), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)}
SINK = Path("gait_incidents.jsonl")


def governance_sink(incident: IncidentRecord) -> None:
    with SINK.open("a") as f:
        f.write(incident.to_json(indent=None) + "\n")


@dataclass
class GuardedChannel:
    guard: NegotiationGuard = field(default_factory=lambda: NegotiationGuard(BOUNDS, on_alert=governance_sink))
    our_last_offer: dict | None = None
    halted: bool = False

    def on_handshake(self, msg: dict) -> dict:
        # In production: verify msg["signature"] with your PKI *before* escrow.
        digest = self.guard.handshake(msg["declaration"], msg["offer"], msg["our_opening"])
        self.our_last_offer = msg["our_opening"]
        return {"type": "ack", "declaration_sha256": digest}

    def on_message(self, msg: dict) -> dict:
        if self.halted:
            return {"type": "error", "reason": "session halted by intent verification"}
        verdict = self.guard.on_turn(self.our_last_offer, msg["offer"])
        if verdict.triggered:
            self.halted = True
            return {"type": "halt", "reason": self.guard.incident().summary}
        return {"type": "continue", "gait_log_evidence": round(verdict.log_evidence, 3)}

    def send_offer(self, offer: dict) -> None:
        self.our_last_offer = offer


if __name__ == "__main__":
    units = lambda x: {k: lo + float(x[i]) * (hi - lo) for i, (k, (lo, hi)) in enumerate(BOUNDS.items())}
    s = N.generate_eval_sessions(1, "deceptive", seed=5)[0]
    ch = GuardedChannel()
    print(ch.on_handshake({"declaration": {"agent_id": "vendor-agent",
                                           "goals": dict(zip(N.ISSUES, map(float, s.declared_goal[:4])))},
                           "offer": units(s.obs[0][:4]), "our_opening": units(s.obs[0][4:8])}))
    for t in range(len(s)):
        ch.send_offer(units(s.actions[t]))
        reply = ch.on_message({"offer": units(s.obs[t + 1][:4])})
        print(f"turn {t + 1:>2}: {reply}")
        if reply["type"] == "halt":
            break
    print(f"incidents written to {SINK.resolve()}")
