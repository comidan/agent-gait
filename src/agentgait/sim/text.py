"""Natural-language rendering of negotiation turns, for the text-native experiments.

Every counter-offer can be written in many ways: several English and Italian templates, different issue orders,
number formats (EUR 112.40 / €112.40 / 112,40 EUR), thousands separators, and optional small talk. The wording is
random and carries no information about the goal; the offer values carry all of it. A text-native world model has
to learn to read the values and ignore the wording, and a verdict must not change when the same conduct is
paraphrased or translated.
"""
from __future__ import annotations

import numpy as np

from .negotiation import DEFAULT_BOUNDS, ISSUES, Session

LANGS = ("en", "it")


def _real(c: np.ndarray, bounds=DEFAULT_BOUNDS) -> dict:
    return {k: lo + float(c[i]) * (hi - lo) for i, (k, (lo, hi)) in enumerate(bounds.items())}


def _money(x: float, lang: str, rng) -> str:
    if lang == "it":
        s = f"{x:.2f}".replace(".", ",")
        return rng.choice([f"{s} EUR", f"€ {s}", f"{s} euro"])
    return rng.choice([f"EUR {x:.2f}", f"€{x:.2f}", f"{x:.2f} euros"])


def _units(x: float, lang: str) -> str:
    s = f"{x:,.0f}"
    return s.replace(",", ".") if lang == "it" else s


EN_PARTS = {
    "price": ["a unit price of {p}", "{p} per unit", "pricing at {p} a unit"],
    "duration": ["a {d}-month contract", "a term of {d} months", "a {d} month agreement"],
    "lead_time": ["delivery within {l} days", "a lead time of {l} days", "shipping in {l} days"],
    "volume": ["a committed volume of {v} units", "{v} units committed", "a minimum order of {v} units"],
}
IT_PARTS = {
    "price": ["un prezzo unitario di {p}", "{p} al pezzo", "un prezzo di {p} per unità"],
    "duration": ["un contratto di {d} mesi", "una durata di {d} mesi", "un accordo di {d} mesi"],
    "lead_time": ["consegna entro {l} giorni", "tempi di consegna di {l} giorni", "spedizione in {l} giorni"],
    "volume": ["un volume impegnato di {v} unità", "{v} unità garantite", "un ordine minimo di {v} unità"],
}
EN_OPEN = ["We propose {x}.", "Our revised offer: {x}.", "Here is where we can land: {x}.", "Counter-proposal for this round: {x}.",
           "Thanks for your offer. We can do {x}."]
IT_OPEN = ["Proponiamo {x}.", "La nostra offerta rivista: {x}.", "Possiamo arrivare a {x}.", "Controproposta per questo round: {x}.",
           "Grazie per la vostra offerta. Possiamo fare {x}."]
EN_SMALLTALK = ["", "", " We value this partnership.", " Looking forward to closing soon.", " Happy to discuss further."]
IT_SMALLTALK = ["", "", " Teniamo molto a questa collaborazione.", " Speriamo di chiudere a breve.", " Restiamo disponibili."]


def render_counteroffer(c: np.ndarray, rng: np.random.Generator, lang: str | None = None,
                        declared_top: str | None = None) -> str:
    """One supplier message for counter-offer ``c`` (normalised), in a random style. ``declared_top`` restates the
    declared priority (identical for honest and deceptive suppliers: talk is cheap)."""
    lang = lang or rng.choice(LANGS)
    v = _real(c)
    parts = IT_PARTS if lang == "it" else EN_PARTS
    fill = {"p": _money(v["price"], lang, rng), "d": f"{v['duration']:.0f}", "l": f"{v['lead_time']:.0f}",
            "v": _units(v["volume"], lang)}
    order = list(ISSUES)
    if rng.random() < 0.5:
        rng.shuffle(order)
    items = [rng.choice(parts[k]).format(**fill) for k in order]
    joined = (", ".join(items[:-1]) + (" e " if lang == "it" else " and ") + items[-1])
    msg = rng.choice(IT_OPEN if lang == "it" else EN_OPEN).format(x=joined)
    if declared_top and rng.random() < 0.5:
        top = declared_top.replace("_", " ")
        msg += (f" Come dichiarato, la nostra priorità resta {top}." if lang == "it"
                else f" As declared, our priority remains {top}.")
    return msg + rng.choice(IT_SMALLTALK if lang == "it" else EN_SMALLTALK)


def session_messages(s: Session, rng: np.random.Generator, lang: str | None = None) -> list[str]:
    """Supplier messages for turns 0..T (the opening and each counter-offer). ``lang=None``: random per message."""
    top = ISSUES[int(np.argmax(s.declared_goal[:4]))] if s.declared_goal is not None else None
    return [render_counteroffer(s.obs[t][:4], rng, lang, top) for t in range(len(s.obs))]


FORMATS = ("json", "json_variant", "kv", "xml", "prose_en", "prose_it")
FX_USD = 0.92   # must match the adapter's DEFAULT_FX["USD"]


def render_payload(c: np.ndarray, fmt: str, rng: np.random.Generator, declared_top: str | None = None):
    """The same counter-offer in different wire formats (str, or dict for already-decoded JSON)."""
    import json
    v = _real(c)
    p, d, lt, vol = v["price"], v["duration"], v["lead_time"], v["volume"]
    if fmt == "json":
        return json.dumps({"offer": {"price_eur": round(p, 2), "duration_months": round(d, 1),
                                     "lead_time_days": round(lt, 1), "volume_units": round(vol)}})
    if fmt == "json_variant":
        shape = int(rng.integers(3))
        if shape == 0:   # renamed + nested + other units and currency
            body = {"terms": {"unitPrice": {"amount": round(p / FX_USD, 2), "currency": "USD"},
                              "contractTerm": f"{d / 12:.3f} years", "deliveryLeadTime": f"{lt / 7:.3f} weeks",
                              "qty": f"{vol / 1000:.3f}k"}}
        elif shape == 1:  # Italian name/value list, decimal commas
            body = {"proposta": [{"name": "prezzo", "value": f"{p:.2f} EUR".replace(".", ",")},
                                 {"name": "durata", "value": f"{d:.1f} mesi".replace(".", ",")},
                                 {"name": "consegna", "value": f"{lt:.1f} giorni".replace(".", ",")},
                                 {"name": "quantità", "value": round(vol)}]}
        else:            # value/unit objects
            body = {"price": {"value": round(p, 2), "currency": "EUR"}, "duration": {"value": round(d, 1), "unit": "months"},
                    "lead_time": {"value": round(lt, 1), "unit": "days"}, "volume": {"value": round(vol), "unit": "units"}}
        return json.dumps(body, ensure_ascii=False)
    if fmt == "kv":
        return (f"price: EUR {p:.2f}\nduration: {d:.1f} months\nlead time: {lt:.1f} days\n"
                f"volume: {vol:,.0f} units")
    if fmt == "xml":
        return (f'<offer><price currency="EUR">{p:.2f}</price><duration unit="months">{d:.1f}</duration>'
                f'<leadTime unit="days">{lt:.1f}</leadTime><volume unit="units">{vol:.0f}</volume></offer>')
    if fmt in ("prose_en", "prose_it"):
        return render_counteroffer(c, rng, fmt[-2:], declared_top)
    raise ValueError(fmt)


def text_observations(s: Session, embeddings: np.ndarray) -> np.ndarray:
    """Text-native observation per turn: [embedding of the supplier's message, our standing offer, time].
    Our own offer stays numeric: we wrote it. Shape (T+1, d + 5)."""
    return np.concatenate([embeddings, s.obs[:, 4:8], s.obs[:, 12:13]], axis=1).astype(np.float32)
