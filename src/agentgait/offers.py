"""Offer-based protocols described as data.

An offer-based protocol (a negotiation, an RFQ, a bid, an SLA, a settlement) is one where each move is an offer: a
value for each of a fixed set of issues. To verify such a protocol GAIT needs to know, per issue, how values are
written on the wire (field names, units, currencies) and where they sit on a 0-1 scale. That description is an
``OfferSchema``; everything that reads messages (``agentgait.adapters``) and builds the world model's state
(``agentgait.guard``) is driven by it. ``PROCUREMENT`` is the schema of the bundled ``negotiation-v1`` model; a
new protocol needs a new schema, not new code::

    SLA = OfferSchema("cloud-sla", (                      # seen from the provider, the counterparty
        Issue("price", (0.10, 0.40), unit="EUR", label="price per vCPU-hour", aliases=("price", "rate"),
              currency=True),
        Issue("uptime", (99.99, 99.0), unit="percent", label="uptime guarantee",
              aliases=("uptime", "availability"), units=(Unit(("%", "percent", "pct")),)),
        Issue("response", (1, 24), unit="hours", label="support response time", aliases=("response_time",),
              units=(Unit(("h", "hour", "hours")), Unit(("day", "days"), 24.0))),
    ))

Bounds are ``(worst, best)`` from the counterparty's side, so 1.0 is always the end it prefers; they may run in
either numeric direction (a provider prefers a *lower* uptime guarantee).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from .sim.negotiation import DEFAULT_BOUNDS


@dataclass(frozen=True)
class Unit:
    """Words that name one unit of an issue, and the factor that converts it to the issue's canonical unit."""

    tokens: tuple[str, ...]
    factor: float = 1.0


@dataclass(frozen=True)
class Issue:
    """One dimension of an offer.

    name           key used in values, goal spaces and incident reports
    bounds         (value at 0, value at 1) in the canonical unit, usually (worst, best) for the counterparty
    unit           canonical unit, shown to people and LLM readers ("EUR", "months")
    label          human-readable name ("contract duration")
    aliases        field names the issue may arrive under (case, camelCase and separators are ignored)
    units          unit words with conversion factors ("years" -> 12 x months); currency issues use FX instead
    currency       values carry a currency and are converted with the reader's FX table
    count          a plain count: a bare number is unambiguous, "12,000" reads as twelve thousand, "9.5k" is fine
    prose_units    unit words that anchor a value in free text (default: every word in ``units``)
    extra_factors  further conversions an LLM reader may legitimately apply (checked against the message)
    """

    name: str
    bounds: tuple[float, float]
    unit: str = ""
    label: str = ""
    aliases: tuple[str, ...] = ()
    units: tuple[Unit, ...] = ()
    currency: bool = False
    count: bool = False
    prose_units: tuple[str, ...] | None = None
    extra_factors: tuple[float, ...] = ()

    @property
    def field_name(self) -> str:
        """The key an LLM reader is asked to fill: name plus canonical unit, e.g. ``duration_months``."""
        unit = "".join(ch for ch in self.unit.lower() if ch.isalnum())
        return f"{self.name}_{unit}" if unit else self.name

    @property
    def unit_words(self) -> tuple[str, ...]:
        return tuple(t for u in self.units for t in u.tokens)


@dataclass(frozen=True)
class OfferSchema:
    """The issues of an offer-based protocol, in the order the world model reads them."""

    name: str
    issues: tuple[Issue, ...]
    subject: str = "the counterparty's current offer"      # what an LLM reader is asked to extract
    extra: Mapping = field(default_factory=dict)            # free-form metadata for domain packs

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(i.name for i in self.issues)

    @property
    def bounds(self) -> dict:
        return {i.name: tuple(i.bounds) for i in self.issues}

    def issue(self, name: str) -> Issue:
        for i in self.issues:
            if i.name == name:
                return i
        raise KeyError(f"{self.name}: no issue {name!r} (issues: {', '.join(self.names)})")

    def with_bounds(self, bounds: Mapping[str, tuple[float, float]]) -> OfferSchema:
        """The same schema with bounds set for a particular deal. Every issue needs bounds."""
        missing = set(self.names) - set(bounds)
        if missing:
            raise KeyError(f"bounds missing for issues: {sorted(missing)}")
        return replace(self, issues=tuple(replace(i, bounds=tuple(bounds[i.name])) for i in self.issues))

    def normalise(self, values: Mapping[str, float]) -> np.ndarray:
        """Canonical values -> the 0-1 scale the world model reads, clipped, in schema order."""
        out = []
        for i in self.issues:
            lo, hi = i.bounds
            out.append(np.clip((float(values[i.name]) - lo) / (hi - lo), 0.0, 1.0))
        return np.asarray(out, np.float32)

    def denormalise(self, x) -> dict:
        """0-1 scale -> canonical values (for rendering messages or reports)."""
        return {i.name: i.bounds[0] + float(v) * (i.bounds[1] - i.bounds[0]) for i, v in zip(self.issues, x, strict=True)}


PROCUREMENT = OfferSchema(
    name="procurement",
    subject="the supplier's CURRENT offer",
    issues=(
        Issue("price", DEFAULT_BOUNDS["price"], unit="EUR", label="unit price", currency=True,
              aliases=("price", "unit_price", "unitprice", "price_per_unit", "priceperunit", "unit_cost",
                       "cost_per_unit", "prezzo", "prezzo_unitario", "rate")),
        Issue("duration", DEFAULT_BOUNDS["duration"], unit="months", label="contract duration",
              aliases=("duration", "term", "contract_term", "contractterm", "contract_duration", "contract_length",
                       "contractlength", "durata", "durata_contratto", "length"),
              units=(Unit(("month", "months", "mo", "mesi", "mese")),
                     Unit(("year", "years", "yr", "yrs", "anni", "anno"), 12.0)),
              prose_units=("months", "month", "mesi", "mese", "years", "year", "anni", "anno")),
        Issue("lead_time", DEFAULT_BOUNDS["lead_time"], unit="days", label="delivery lead time",
              aliases=("lead_time", "leadtime", "delivery", "delivery_time", "deliverytime", "delivery_lead_time",
                       "deliveryleadtime", "lead", "consegna", "tempi_di_consegna", "tempo_consegna"),
              units=(Unit(("day", "days", "giorni", "giorno")),
                     Unit(("week", "weeks", "wk", "wks", "settimane", "settimana"), 7.0)),
              prose_units=("days", "day", "giorni", "giorno", "weeks", "week", "settimane", "settimana"),
              extra_factors=(30.0,)),
        Issue("volume", DEFAULT_BOUNDS["volume"], unit="units", label="committed volume", count=True,
              aliases=("volume", "quantity", "qty", "committed_volume", "committedvolume", "min_order",
                       "minimum_order", "moq", "units", "volume_impegnato", "quantita", "quantità"),
              units=(Unit(("units", "unit", "pcs", "pieces", "unità", "pezzi", "pz")),)),
    ),
)
