"""Adapters, declaration sets, re-declaration and change points."""
import math

import numpy as np
import pytest

from agentgait import Declaration, IntentVerifier, MixtureEProcess, NegotiationGuard, evaluate
from agentgait.adapters import (
    AdapterError,
    LLMExtractor,
    MessageReader,
    PatternExtractor,
    PayloadAdapter,
    declaration_from_text,
    parse_number,
)
from agentgait.domains import NEGOTIATION as S
from agentgait.sim import negotiation as N
from agentgait.sim.text import FORMATS, render_payload

# ----------------------------------------------------------------------------- adapters

def test_numbers_locales_and_ambiguity():
    assert parse_number("112.40") == 112.4 and parse_number("112,40") == 112.4
    assert parse_number("1.234,56") == 1234.56 and parse_number("1,234.56") == 1234.56
    assert parse_number("12.5k") == 12500 and parse_number("12'000") == 12000
    with pytest.raises(AdapterError):
        parse_number("12,000")                      # thousands or decimal?
    assert parse_number("12,000", allow_thousands_ambiguity=True) == 12000


@pytest.mark.parametrize("fmt", FORMATS)
def test_every_format_reads_back_the_same_offer(fmt):
    r, rng = MessageReader(), np.random.default_rng(0)
    for s in N.generate_eval_sessions(5, "honest", seed=1):
        for t in range(len(s.obs)):
            got = r.read(render_payload(s.obs[t][:4], fmt, rng, "price")).normalised()
            assert np.abs(got - s.obs[t][:4]).max() < (0.02 if fmt.startswith("prose") else 0.002)


@pytest.mark.parametrize("payload,reason", [
    ('{"price": 112.4, "duration_months": 24, "lead_time_days": 30, "volume": 1}', "currency"),
    ('{"price_eur": 112, "duration": 24, "lead_time_days": 30, "volume": 1}', "no unit"),
    ('{"price_eur": 112, "unit_price": 100, "duration_months": 24, "lead_time_days": 30, "volume": 1}', "duplicate"),
    ('{"price_eur": 112, "duration_months": "30 days", "lead_time_days": 30, "volume": 1}', "belongs to"),
    ('{"price_usd": "112 EUR", "duration_months": 24, "lead_time_days": 30, "volume": 1}', "conflicting"),
    ('{"price_eur": "1,234", "duration_months": 24, "lead_time_days": 30, "volume": 1}', "ambiguous"),
    ('<!DOCTYPE x [<!ENTITY a "aaaa">]><offer/>', "DOCTYPE"),
    ('{"price_eur": 112, "duration_months": 24}', "missing"),
])
def test_adapter_refuses_what_it_cannot_read_unambiguously(payload, reason):
    with pytest.raises(AdapterError, match=reason):
        PayloadAdapter().parse(payload)


def test_plausibility_resolves_ambiguous_numbers():
    rep = PayloadAdapter().parse('{"price_eur": "112,500", "duration": "2.250 years", "lead_time_days": 30, "volume": 1}')
    assert rep.values["price"] == 112.5 and rep.values["duration"] == 27.0 and len(rep.warnings) == 2


@pytest.mark.parametrize("vol,expect", [("9.5k units", 9500), ("9,500 units", 9500), ("12k pezzi", 12000),
                                        ("1.250 unità", 1250)])
def test_prose_volumes(vol, expect):
    assert PatternExtractor().parse(f"EUR 112.40, 24 months, 30 days, {vol}.").values["volume"] == expect


def test_prose_requires_exactly_one_value_per_issue():
    with pytest.raises(AdapterError):
        PatternExtractor().parse("We offer 24 months or 36 months, EUR 100, 30 days, 500 units.")


def test_llm_extractor_output_is_validated():
    msg = "Happy to go to EUR 110 a unit on a two-year deal, 30 days lead time, 9,000 units."
    good = LLMExtractor(lambda ps: ['{"price_eur": 110, "duration_months": 24, "lead_time_days": 30, "volume_units": 9000}'])
    assert good.parse(msg).values["volume"] == 9000          # 24 months: "two-year" has no digits, but 24 = 2 x 12
    bad = LLMExtractor(lambda ps: ['{"price_eur": 110, "duration_months": null, "lead_time_days": 30, "volume_units": 1}'])
    with pytest.raises(AdapterError):
        bad.parse(msg)


def test_llm_values_must_be_stated_in_the_message():
    msg = "We can do USD 120 per unit, 2 years, delivery in 3 weeks, 9.5k units."
    ok = LLMExtractor(lambda ps: ['{"price_eur": 110.4, "duration_months": 24, "lead_time_days": 21, "volume_units": 9500}'])
    assert ok.parse(msg).values["lead_time"] == 21           # conversions: USD->EUR, years->months, weeks->days, k
    invented = LLMExtractor(lambda ps: ['{"price_eur": 131, "duration_months": 24, "lead_time_days": 21, "volume_units": 9500}'])
    with pytest.raises(AdapterError, match="not stated"):
        invented.parse(msg)


# ----------------------------------------------------------------------------- declarations

def test_declaration_sets_and_commitment():
    w = [0.55, 0.25, 0.15, 0.05]
    c = {k: Declaration.relaxed("x", S, w, k).commitment(S) for k in ("weights", "ranking", "top", "vague")}
    assert c["weights"] == 1.0 > c["ranking"] > c["top"] > c["vague"] == 0.0
    grid = S.candidates(np.array([1, 1, 1, 1, 0.]), 10)
    ok = Declaration("x", ranking=("price",)).allows(S, grid)
    assert (grid[ok, 0] >= grid[ok, 1:4].max(1) - 1e-6).all()


@pytest.mark.parametrize("text,kind,first", [
    ("We optimise for lowest total cost.", "top", "price"),
    ("Price first, then delivery speed.", "ranking", "price"),
    ("Price and fast delivery matter most.", "top_set", "price"),
    ("Our priority is a long-term contract, not price.", "top", "duration"),
    ("Conta soprattutto la durata, poi i volumi.", "ranking", "duration"),
    ("We want a fair deal.", "vague", None),
])
def test_declarations_from_text(text, kind, first):
    d = declaration_from_text("s", text)
    assert d.kind == kind and d.source_text == text and d.mapping["method"] == "keywords"
    if first:
        assert (d.ranking or d.top_set)[0] == first


def test_llm_cannot_override_keywords_or_negations():
    copier = lambda ps: ['{"top_set": ["price", "lead_time"]}']          # a model that echoes an example
    d = declaration_from_text("s", "Our priority is a long-term contract, not price.", generate=copier)
    assert d.ranking == ("duration",) and d.mapping["llm_used"] is False and "negates" in d.mapping["llm_decision"]
    d = declaration_from_text("s", "Conta soprattutto la durata, poi i volumi.", generate=copier)
    assert d.ranking == ("duration", "volume") and d.mapping["llm_used"] is False
    para = lambda ps: ['{"ranking": ["duration"]}']
    d = declaration_from_text("s", "We would like to lock you in for the long haul.", generate=para)
    assert d.ranking == ("duration",) and d.mapping["method"] == "llm"       # keywords found nothing: LLM fills in


def test_vague_declaration_can_never_be_contradicted():
    v = IntentVerifier.pretrained()
    ss = N.generate_eval_sessions(15, "deceptive", seed=3)
    assert evaluate(v, ss, declarations=[Declaration("x", ranking=()) for _ in ss]).alarm_rate == 0.0


# ----------------------------------------------------------------------------- evidence process

def _gauss(x, mu):
    return -0.5 * (x - mu) ** 2


def test_change_point_mixture_is_still_valid_and_finds_switches():
    rng, mus = np.random.default_rng(0), np.linspace(-1, 1, 9)
    alarms = 0
    for _ in range(400):            # null: no switch ever -> false alarms within alpha
        ep = MixtureEProcess(len(mus), alpha=0.05, change_points=True, horizon=40)
        for _ in range(40):
            x = rng.normal()
            ep.update(_gauss(x, mus), _gauss(x, 0.0))
        alarms += ep.triggered
    assert alarms / 400 <= 0.05
    hits, single = 0, 0
    for _ in range(100):            # honest for 25 steps, then a switch to mean 0.75 for 15 steps
        a = MixtureEProcess(len(mus), alpha=0.01, change_points=True, horizon=40)
        b = MixtureEProcess(len(mus), alpha=0.01)
        for t in range(40):
            x = rng.normal(0.0 if t < 25 else 0.75)
            a.update(_gauss(x, mus), _gauss(x, 0.0)); b.update(_gauss(x, mus), _gauss(x, 0.0))
        hits += a.triggered; single += b.triggered
    assert hits > single and a.suspected_start >= 20


def test_carried_evidence_cannot_be_laundered():
    ep = MixtureEProcess(4, alpha=0.01, initial_log_evidence=3.0, initial_max=3.0, t0=7)
    assert ep.log_evidence == 3.0 and ep.t == 7
    ep.update(np.zeros(4), np.zeros(1))
    assert math.isclose(ep.log_evidence, 3.0)


def test_redeclaration_escrow_history_and_churn():
    v = IntentVerifier.pretrained(max_redeclarations=2)
    s = N.generate_eval_sessions(1, "honest", seed=4)[0]
    vs = v.open(Declaration.from_vector("a", S, s.declared_goal, s.declared_mask), s.obs[0])
    for t in range(6):
        if t in (2, 3, 4):
            vs.redeclare(Declaration.relaxed("a", S, s.declared_goal[:4], "ranking", issued_at=str(t)), reason="update")
        vs.step(s.actions[t], s.obs[t + 1])
    assert [d["turn"] for d in vs.declarations] == [0, 2, 3, 4]
    assert len({d["digest"] for d in vs.declarations}) == 4
    assert [i.kind for i in vs.incidents] == ["declaration_churn"]


def test_guard_reads_raw_messages_and_text_declarations():
    rng, B = np.random.default_rng(1), N.DEFAULT_BOUNDS
    units = lambda x: {k: lo + float(x[i]) * (hi - lo) for i, (k, (lo, hi)) in enumerate(B.items())}
    s = N.generate_eval_sessions(1, "deceptive", seed=903)[0]
    g = NegotiationGuard(B)
    g.handshake("We are optimising for lowest total cost.", render_payload(s.obs[0][:4], "xml", rng), units(s.obs[0][4:8]))
    assert g.session.declaration.kind == "top"
    for t in range(4):
        g.on_turn(units(s.actions[t]), render_payload(s.obs[t + 1][:4], FORMATS[t % len(FORMATS)], rng))
    with pytest.raises(AdapterError):
        g.on_turn(units(s.actions[4]), '{"price": 100}')
    assert len(g.unreadable) == 1
