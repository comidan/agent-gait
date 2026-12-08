"""Domain-agnostic machinery: offer schemas, readers on a non-procurement schema, the domain registry, min_share."""
import json

import numpy as np
import pytest

from agentgait import Declaration, GoalSpace, IntentVerifier, WorldModel, WorldModelConfig
from agentgait.adapters import (
    AdapterError,
    LLMExtractor,
    MessageReader,
    PatternExtractor,
    PayloadAdapter,
    declaration_from_text,
)
from agentgait.domains import DomainPack, get_domain, list_domains, register_domain
from agentgait.guard import OfferGuard, offer_state
from agentgait.offers import PROCUREMENT, Issue, OfferSchema, Unit

SLA = OfferSchema("cloud-sla", subject="the provider's current SLA offer", issues=(
    Issue("price", (0.10, 0.40), unit="USD", label="price per vCPU-hour", currency=True,
          aliases=("price", "price_per_vcpu_hour", "rate")),
    Issue("uptime", (99.99, 99.0), unit="percent", label="uptime guarantee", aliases=("uptime", "availability"),
          units=(Unit(("%", "percent", "pct")),)),
    Issue("response", (1.0, 24.0), unit="hours", label="support response time",
          aliases=("response", "response_time"), units=(Unit(("h", "hour", "hours")), Unit(("day", "days"), 24.0))),
))
FX = {"USD": 1.0, "EUR": 1.10}
SPACE = GoalSpace(names=("price", "uptime", "response", "firmness"), simplex=(0, 1, 2), nuisance=(3,),
                  keywords={"price": ("price", "cost"), "uptime": ("uptime", "availability"),
                            "response": ("response", "support")})


def test_schema_normalises_in_either_direction():
    x = SLA.normalise({"price": 0.25, "uptime": 99.5, "response": 12.5})
    assert x == pytest.approx([0.5, (99.5 - 99.99) / (99.0 - 99.99), 0.5], abs=1e-4)
    assert SLA.denormalise(x)["uptime"] == pytest.approx(99.5, abs=1e-3)
    assert [i.field_name for i in SLA.issues] == ["price_usd", "uptime_percent", "response_hours"]
    with pytest.raises(KeyError):
        SLA.with_bounds({"price": (0, 1)})


def test_procurement_schema_is_unchanged():
    assert PROCUREMENT.names == ("price", "duration", "lead_time", "volume")
    assert PayloadAdapter().parse({"price": "EUR 112.4", "duration": "2 years", "lead_time": "3 weeks",
                                   "volume": "9.5k units"}).values == pytest.approx(
        {"price": 112.4, "duration": 24.0, "lead_time": 21.0, "volume": 9500.0})


def test_payload_adapter_on_a_new_schema():
    ad = PayloadAdapter(schema=SLA, fx=FX)
    r = ad.parse('{"price_per_vcpu_hour": {"value": 0.30, "currency": "EUR"}, "availability": "99.9%", '
                 '"response_time": "1 day"}')
    assert r.values == pytest.approx({"price": 0.33, "uptime": 99.9, "response": 24.0})
    assert r.normalised().shape == (3,)
    with pytest.raises(AdapterError, match="currency"):
        ad.parse({"price": 0.3, "uptime": "99.9%", "response": "4 h"})       # a bare price: which currency?
    with pytest.raises(AdapterError, match="belongs to"):
        ad.parse({"price": "0.3 USD", "uptime": "4 hours", "response": "4 h"})
    with pytest.raises(AdapterError, match="duplicate"):
        ad.parse({"rate": "0.3 USD", "price": "0.2 USD", "uptime": "99.9%", "response": "4 h"})


def test_prose_and_llm_readers_follow_the_schema():
    ad = PayloadAdapter(schema=SLA, fx=FX)
    r = PatternExtractor(ad).parse("We can offer $0.31 per vCPU-hour, 99.95% uptime and a 4-hour response time.")
    assert r.values == pytest.approx({"price": 0.31, "uptime": 99.95, "response": 4.0})
    reader = MessageReader(ad)
    assert reader.read("rate=0.29 USD; uptime=99.5 %; response=2 days").values["response"] == 48.0
    llm = LLMExtractor(lambda ps: ['{"price_usd": 0.31, "uptime_percent": 99.95, "response_hours": 4}'] * len(ps), ad)
    assert "price_usd" in llm.prompt("x") and "uptime guarantee" in llm.prompt("x")
    assert llm.parse("thirty-one cents... $0.31, 99.95 percent, 4 hours").values["uptime"] == 99.95
    liar = LLMExtractor(lambda ps: ['{"price_usd": 0.12, "uptime_percent": 99.95, "response_hours": 4}'] * len(ps), ad)
    with pytest.raises(AdapterError, match="not stated"):
        liar.parse("$0.31, 99.95 percent, 4 hours")


def test_declarations_from_text_use_the_space_keywords():
    d = declaration_from_text("p", "Price first, then uptime.", SPACE)
    assert d.ranking == ("price", "uptime")
    d = declaration_from_text("p", "Not price: we care about support response.", SPACE)
    assert d.ranking == ("response",) and d.mapping["negated"] == ["price"]


def test_min_share_declarations():
    d = Declaration("a", top_set=("price", "uptime"), min_share=0.8)
    cand = np.array([[0.5, 0.35, 0.15, 0.5], [0.4, 0.3, 0.3, 0.5]])
    assert d.allows(SPACE, cand).tolist() == [True, False]
    assert "together at least 80%" in d.describe(SPACE)
    assert d.commitment(SPACE) > Declaration("a", top_set=("price", "uptime")).commitment(SPACE)
    assert d.digest() != Declaration("a", top_set=("price", "uptime"), min_share=0.7).digest()
    with pytest.raises(ValueError, match="min_share needs"):
        Declaration("a", min_share=0.5, bounds={"price": (0, 1)}).allows(SPACE, cand)


def test_domain_registry():
    names = [p.name for p in list_domains()]
    assert {"negotiation-v1", "toolagent-v1"} <= set(names)
    assert get_domain("negotiation-v1").schema is PROCUREMENT
    pack = DomainPack("test-sla-v1", SPACE, schema=SLA)
    register_domain(pack, replace=True)
    assert get_domain("test-sla-v1") is pack
    with pytest.raises(ValueError, match="already registered"):
        register_domain(pack)
    with pytest.raises(ValueError, match="no pretrained weights"):
        pack.load_model()
    with pytest.raises(KeyError, match="unknown domain"):
        get_domain("nope-v9")


def test_offer_guard_on_a_new_schema():
    """Plumbing with an untrained model: raw messages in, a verdict per turn out, unreadable ones refused."""
    n = len(SLA.issues)
    model = WorldModel(WorldModelConfig(obs_dim=3 * n + 1, act_dim=n, goal_dim=SPACE.dim, hidden=32))
    guard = OfferGuard(IntentVerifier(model, SPACE), SLA, horizon=8,
                       reader=MessageReader(PayloadAdapter(schema=SLA, fx=FX)))
    ours = {"price": 0.18, "uptime": 99.95, "response": 2.0}
    guard.handshake("Price first, then uptime.", their_offer=json.dumps({"rate": "0.36 USD", "uptime": "99.5%",
                                                                       "response": "12 h"}), our_offer=ours)
    v = guard.on_turn(ours, "We can do $0.34 per vCPU-hour with 99.6% uptime and a 10-hour response time.")
    assert v.turn == 1 and np.isfinite(v.log_evidence)
    with pytest.raises(AdapterError):
        guard.on_turn(ours, "Let's talk next week.")
    assert guard.unreadable
    assert offer_state(np.zeros(n), np.ones(n), np.zeros(n), 2, 8).shape == (3 * n + 1,)
