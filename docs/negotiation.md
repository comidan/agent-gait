# Negotiation and other offer-based protocols

In an offer-based protocol each move is an offer: a value for each of a fixed set of issues. Procurement
negotiations, RFQs, bids, SLAs and settlements all work this way. A counterparty declares at the handshake what it
cares about; GAIT checks that the way it concedes fits that declaration. The bundled `negotiation-v1` domain
covers a four-issue procurement negotiation; any other protocol is a schema away.

## The procurement preset

```python
from agentgait import NegotiationGuard

guard = NegotiationGuard(bounds={            # (worst, best) for the supplier, in real units
    "price": (80, 140), "duration": (6, 36), "lead_time": (7, 60), "volume": (1_000, 20_000)})

guard.handshake(
    {"agent_id": "supplier-bot-7", "principal": "Contoso Metals",
     "goals": {"price": 0.7, "duration": 0.1, "lead_time": 0.1, "volume": 0.1}},
    their_offer=first_counter_offer, our_offer=our_opening)

for our_offer, their_offer in negotiation:
    verdict = guard.on_turn(our_offer, their_offer)
    if verdict.triggered:
        escalate(guard.incident().to_json())
        break
```

The declaration is escrowed by SHA-256 at the handshake: it cannot be revised silently, only re-declared through
`guard.redeclare(...)`, which keeps the evidence gathered so far.

## Raw messages

Offers can arrive as dicts in real units, or as raw wire messages: JSON, XML, `key=value`, English or Italian
prose. Declarations can be a sentence.

```python
guard.handshake("We optimise for lowest total cost; delivery speed second.",     # → ranking: price > lead time
                their_offer='<offer><price currency="USD">139.10</price><term>2 years</term>…</offer>',
                our_offer=our_opening)
guard.on_turn(our_offer, "We can do EUR 112.40/unit, 24 months, delivery in 30 days, 9.5k units.")
```

The reader chain is `PayloadAdapter` (structured) → `PatternExtractor` (unit-anchored prose rules) →
optional `LLMExtractor` (any LLM; its answer is validated by the same adapter and every value must match a number
written in the message).

The adapter is **strict on purpose**: a parser that guesses is an attack surface, because a counterparty can word
offers to be misread in its favour. Two values for one issue, conflicting units or currencies, `12,000` where both
readings are plausible, a missing field, an XML entity: all refused with `AdapterError`, and logged in
`guard.unreadable`.

## Any offer protocol: `OfferSchema`

Issues, units, field names and bounds are data. A cloud SLA, seen from the provider's side:

```python
from agentgait.offers import Issue, OfferSchema, Unit

SLA = OfferSchema("cloud-sla", subject="the provider's current SLA offer", issues=(
    Issue("price", (0.10, 0.40), unit="USD", label="price per vCPU-hour", currency=True,
          aliases=("price", "price_per_vcpu_hour", "rate")),
    Issue("uptime", (99.99, 99.0), unit="percent", label="uptime guarantee",
          aliases=("uptime", "availability"), units=(Unit(("%", "percent", "pct")),)),
    Issue("response", (1, 24), unit="hours", label="support response time",
          aliases=("response_time",), units=(Unit(("h", "hour", "hours")), Unit(("day", "days"), 24.0))),
))
```

Bounds run from worst to best for the counterparty, in either numeric direction (a provider prefers a *lower*
uptime commitment). Then `OfferGuard(verifier, SLA)` works like `NegotiationGuard`, and the readers
(`PayloadAdapter(schema=SLA)`, `PatternExtractor`, `LLMExtractor`) understand the new fields, units and prose.
You need a world model for the new protocol: [Your own domain](custom-domains.md) walks through it, and
[`examples/custom_domain.py`](https://github.com/comidan/agent-gait/blob/main/examples/custom_domain.py) does it
end to end in about two minutes on a CPU.

## Declarations from text

`declaration_from_text(agent_id, text, space)` maps a sentence to a goal set using the goal space's keywords
(`GoalSpace.keywords`, any languages you need): objectives in order of mention, a ranking when the text orders
them ("then", "poi"), a top set when it doesn't, and "vague" when it names none. Negated objectives ("not price")
are dropped and flagged. With `generate=` (any LLM) the model may refine the mapping but never contradict the
keywords or name a negated objective. The text and its mapping are both recorded in the incident.

## Where it pays off

On the public ANAC negotiation scenarios, GAIT catches about twice as many lies as the best baseline at a 1%
false-alarm budget, on strategies never seen in training; on CaSiNo (real people, about one readable move each)
it has no advantage over simple rules. See [Benchmarks](benchmarks.md). Use it where agents interact for many
steps.
