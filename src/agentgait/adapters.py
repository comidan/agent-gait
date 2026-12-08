"""Protocol adapters: whatever arrives on the wire -> the fixed numeric state GAIT's world model reads.

GAIT always receives *text*: a JSON payload in an A2A message, MCP tool-call arguments, a key-value block, an XML
document, or plain prose. The world model never sees that text; an adapter turns each message into canonical
values (for the bundled procurement schema: EUR, months, days, units), which the guard normalises into the state
vector. Rewording, reformatting, renaming fields, switching units or locale must not change the verdict, and that
invariance lives here.

Which issues exist, which field names and unit words they use and where their bounds lie is data: an
``OfferSchema`` (``agentgait.offers``). Every reader takes one; the default is ``PROCUREMENT``.

The adapter is attack surface: a deceptive counterparty can try to exploit ambiguity (a number without a unit,
"12,000" that could be twelve or twelve thousand, a duplicated field, an unexpected currency) instead of lying
through its conduct. So adapters are strict by default: they refuse what they cannot read unambiguously and say
why, and a refusal is itself reportable.

Chain, in order:  ``PayloadAdapter`` (structured: JSON / dict / key-value / XML)
                  -> ``PatternExtractor`` (prose, unit-anchored rules)
                  -> ``LLMExtractor`` (anything, via any LLM; JSON output validated by the PayloadAdapter)
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from .offers import PROCUREMENT, OfferSchema

# Kept for backward compatibility: the procurement schema's tables, as plain dicts.
CANONICAL_UNITS = {i.name: i.unit for i in PROCUREMENT.issues}
DEFAULT_ALIASES: dict[str, tuple[str, ...]] = {i.name: i.aliases for i in PROCUREMENT.issues}
UNIT_TOKENS: dict[str, tuple[str, float]] = {t: (i.name, u.factor) for i in PROCUREMENT.issues for u in i.units
                                             for t in u.tokens}

CURRENCY_TOKENS = {"eur": "EUR", "€": "EUR", "euro": "EUR", "euros": "EUR", "usd": "USD", "$": "USD", "dollars": "USD",
                   "gbp": "GBP", "£": "GBP", "pounds": "GBP", "chf": "CHF"}
DEFAULT_FX = {"EUR": 1.0, "USD": 0.92, "GBP": 1.17, "CHF": 1.05}   # to EUR; set real rates in production

_NUM = r"[-+]?\d[\d.,']*\d|\d"


class AdapterError(ValueError):
    """The message could not be read unambiguously. ``reason`` says why; treat as reportable."""


@dataclass
class ParseReport:
    values: dict                       # canonical units, one entry per issue of the schema
    method: str                        # "json" | "kv" | "xml" | "dict" | "pattern" | "llm"
    sources: dict = field(default_factory=dict)    # issue -> where it came from (key path or matched text)
    warnings: list = field(default_factory=list)
    schema: OfferSchema = PROCUREMENT

    def normalised(self, bounds: Mapping | None = None) -> np.ndarray:
        """0-1 per issue (counterparty-favourable direction), clipped, in schema order, as the world model expects."""
        schema = self.schema.with_bounds(bounds) if bounds is not None else self.schema
        return schema.normalise(self.values)


# ----------------------------------------------------------------------------- numbers


def parse_number(text: str, *, allow_thousands_ambiguity: bool = False) -> float:
    """Locale-aware: '112.40', '112,40', '1.234,56', '1,234.56', '12k', "12'000".
    A single separator followed by exactly three digits ('12,000' or '12.000') is ambiguous (twelve thousand or
    twelve point zero): refused unless ``allow_thousands_ambiguity`` (then read as thousands, e.g. for counts)."""
    t = str(text).strip().lower().replace(" ", "").replace(" ", "").replace("'", "")
    mult = 1.0
    if t.endswith("k"):
        mult, t = 1000.0, t[:-1]
    elif t.endswith("m") and re.fullmatch(r"[\d.,]+m", t):
        mult, t = 1e6, t[:-1]
    if not re.fullmatch(r"[-+]?[\d.,]+", t):
        raise AdapterError(f"not a number: {text!r}")
    dots, commas = t.count("."), t.count(",")
    if dots and commas:                                   # the last separator is the decimal one
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        thou = "," if dec == "." else "."
        t = t.replace(thou, "").replace(dec, ".")
    elif dots + commas == 1:
        sep = "." if dots else ","
        whole, frac = t.split(sep)
        if len(frac) == 3 and whole not in ("", "0", "-0", "+0") and mult == 1.0:   # '12.345k' is decimal
            if not allow_thousands_ambiguity:
                raise AdapterError(f"ambiguous separator in {text!r} (thousands or decimal?)")
            t = whole + frac
        else:
            t = whole + "." + frac
    elif dots + commas > 1:                               # repeated separator: thousands grouping
        sep = "." if dots else ","
        groups = t.split(sep)
        if not all(len(g) == 3 for g in groups[1:]):
            raise AdapterError(f"malformed number {text!r}")
        t = "".join(groups)
    return float(t) * mult


# ----------------------------------------------------------------------------- structured payloads


def _norm_key(k: str) -> str:
    k = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(k))      # camelCase -> camel_case
    return re.sub(r"[^a-z0-9àèéìòù€$£%]+", "_", k.strip().lower()).strip("_")


def _flatten(obj, prefix: str = "") -> dict:
    out: dict = {}
    if isinstance(obj, Mapping):
        value_like = {_norm_key(k) for k in obj} & {"value", "amount", "quantity_value", "number"}
        if value_like and len(obj) <= 4:                    # {"value": 2, "unit": "years"} leaf
            out[prefix] = dict(obj)
            return out
        for k, v in obj.items():
            out.update(_flatten(v, f"{prefix}.{_norm_key(k)}" if prefix else _norm_key(k)))
    elif isinstance(obj, list):
        if all(isinstance(x, Mapping) and ({"name", "value"} <= {_norm_key(k) for k in x}
                                            or {"field", "value"} <= {_norm_key(k) for k in x}) for x in obj) and obj:
            for x in obj:                                    # [{"name": "price", "value": ...}, ...]
                nx = {_norm_key(k): v for k, v in x.items()}
                out.update(_flatten({k: v for k, v in nx.items() if k not in ("name", "field")},
                                    f"{prefix}.{_norm_key(nx.get('name', nx.get('field')))}"))
        else:
            for i, x in enumerate(obj):
                out.update(_flatten(x, f"{prefix}.{i}"))
    else:
        out[prefix] = obj
    return out


def _xml_to_dict(text: str) -> dict:
    if re.search(r"<!(DOCTYPE|ENTITY)", text, flags=re.IGNORECASE):
        raise AdapterError("XML with DOCTYPE/ENTITY declarations is refused (entity-expansion attacks)")
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise AdapterError(f"invalid XML: {e}") from None

    def conv(el):
        kids = list(el)
        if not kids:
            if el.attrib:
                return {**{_norm_key(k): v for k, v in el.attrib.items()}, "value": (el.text or "").strip()}
            return (el.text or "").strip()
        return {_norm_key(c.tag): conv(c) for c in kids}
    return {_norm_key(root.tag): conv(root)}


def _kv_to_dict(text: str) -> dict:
    out = {}
    for part in re.split(r"[\n;]+", text):
        m = re.match(r"\s*([A-Za-zÀ-ÿ_][\w À-ÿ\-]*?)\s*[:=]\s*(.+?)\s*$", part)
        if m:
            out[m.group(1)] = m.group(2)
    if not out:
        raise AdapterError("not a key-value payload")
    return out


@dataclass
class PayloadAdapter:
    """Structured payload -> canonical values, for the issues of ``schema``.

    bounds         issue -> (value at 0, value at 1); default: the schema's own bounds
    aliases        issue -> accepted key names (case/camel/underscore-insensitive; matched on the last key segment);
                   default: the schema's aliases
    default_units  issue -> unit assumed when the payload gives none (e.g. {"duration": "months"}); without it a
                   bare number for that issue is refused as ambiguous
    fx             currency -> rate into the currency issues' canonical currency
    schema         the protocol's issues (``agentgait.offers``); default: procurement
    """

    bounds: Mapping | None = None
    aliases: Mapping | None = None
    default_units: Mapping = field(default_factory=dict)
    fx: Mapping = field(default_factory=lambda: dict(DEFAULT_FX))
    schema: OfferSchema = PROCUREMENT

    def __post_init__(self):
        if self.bounds is not None:
            self.schema = self.schema.with_bounds(self.bounds)
        self.bounds = self.schema.bounds
        if self.aliases is None:
            self.aliases = {i.name: i.aliases or (i.name,) for i in self.schema.issues}
        self._units = {t: (i.name, u.factor) for i in self.schema.issues if not i.currency
                       for u in i.units for t in u.tokens}

    def parse(self, payload) -> ParseReport:
        if isinstance(payload, Mapping):
            data, method = dict(payload), "dict"
        else:
            text = payload.decode() if isinstance(payload, bytes) else str(payload)
            s = text.strip()
            if s.startswith(("{", "[")):
                try:
                    data, method = json.loads(s), "json"
                except json.JSONDecodeError as e:
                    raise AdapterError(f"invalid JSON: {e}") from None
            elif s.startswith("<"):
                data, method = _xml_to_dict(s), "xml"
            else:
                data, method = _kv_to_dict(s), "kv"
        flat = _flatten(data)
        alias_of = {_norm_key(a): issue for issue, names in self.aliases.items() for a in names}
        found: dict = {}
        for path, val in flat.items():
            segs = path.split(".")
            last = segs[-1]
            issue, unit_hint = alias_of.get(last), None
            if issue is None:                              # unit in the key name: price_eur, duration_months ...
                m = re.match(r"(.+?)_([a-z€$£%]+)$", last)
                if m and _norm_key(m.group(1)) in alias_of:
                    issue, unit_hint = alias_of[_norm_key(m.group(1))], m.group(2)
            if issue is None and len(segs) > 1 and segs[-1] in ("value", "amount") and segs[-2] in alias_of:
                issue = alias_of[segs[-2]]
            if issue is None:
                continue
            if issue in found:
                raise AdapterError(f"duplicate fields for {issue}: {found[issue][0]!r} and {path!r}")
            found[issue] = (path, val, unit_hint)
        missing = [k for k in self.schema.names if k not in found]
        if missing:
            raise AdapterError(f"missing fields: {missing}")
        values, sources, warnings = {}, {}, []
        for issue, (path, val, unit_hint) in found.items():
            values[issue] = self._value(issue, val, unit_hint, warnings)
            sources[issue] = path
        return ParseReport(values, method, sources, warnings, self.schema)

    def _value(self, issue: str, val, unit_hint: str | None, warnings: list) -> float:
        unit = unit_hint
        if isinstance(val, Mapping):
            nv = {_norm_key(k): v for k, v in val.items()}
            raw = nv.get("value", nv.get("amount", nv.get("number")))
            unit = nv.get("unit") or nv.get("currency") or nv.get("uom") or unit
        else:
            raw = val
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            num, text_unit = float(raw), None
        else:
            m = re.search(_NUM, str(raw))
            if not m:
                raise AdapterError(f"{issue}: no number in {raw!r}")
            rest = (str(raw)[:m.start()] + " " + str(raw)[m.end():]).strip().lower()
            num_text = m.group()
            if re.match(r"\s*k\b", str(raw)[m.end():].lower()):
                num_text += "k"
                rest = rest.replace("k", "", 1).strip()
            text_unit = rest or None
            both = " ".join(str(u) for u in (unit, text_unit) if u) or None   # key hint AND value text must agree
            try:
                num = parse_number(num_text, allow_thousands_ambiguity=self.schema.issue(issue).count)
            except AdapterError as e:
                if "ambiguous" not in str(e):
                    raise
                return self._disambiguate(issue, num_text, both, warnings, e)
            return self._to_canonical(issue, num, both, warnings)
        both = " ".join(str(u) for u in (unit, text_unit) if u) or None
        return self._to_canonical(issue, num, both, warnings)

    def _disambiguate(self, issue, num_text, unit, warnings, err):
        """'2.314 years': read both ways; accept only if exactly one reading is plausible for this issue
        (within 3x the issue's bounds). Otherwise refuse."""
        sep = "." if "." in num_text else ","
        whole, frac = num_text.replace("k", "").split(sep)
        mult = 1000.0 if num_text.endswith("k") else 1.0
        lo, hi = sorted(self.bounds[issue])
        readings = []
        for n in (float(whole + frac) * mult, float(f"{whole}.{frac}") * mult):
            v = self._to_canonical(issue, n, unit, [])
            if lo / 3 <= v <= hi * 3:
                readings.append(v)
        if len(readings) != 1:
            raise err
        warnings.append(f"{issue}: ambiguous number {num_text!r} resolved by plausibility")
        return readings[0]

    def _to_canonical(self, issue: str, num: float, unit, warnings: list) -> float:
        spec = self.schema.issue(issue)
        tokens = [t for t in re.split(r"[\s/()\-_]+", str(unit).lower()) if t] if unit else []
        units_seen = {self._units[t] for t in tokens if t in self._units and t not in CURRENCY_TOKENS}
        if len({u for u in units_seen if u[0] == issue}) > 1:
            raise AdapterError(f"{issue}: conflicting units in {unit!r}")
        if spec.currency:
            curs = {CURRENCY_TOKENS[t] for t in tokens if t in CURRENCY_TOKENS}
            if len(curs) > 1:
                raise AdapterError(f"{issue}: conflicting currencies {sorted(curs)}")
            cur = next(iter(curs), None)
            cur = cur or (self.default_units.get(issue) if not tokens else None)
            if cur is None:
                raise AdapterError(f"{issue} without a recognised currency ({unit!r})")
            if cur not in self.fx:
                raise AdapterError(f"no FX rate for {cur}")
            return num * self.fx[cur]
        wrong = next((t for t in tokens if t in self._units and self._units[t][0] != issue), None)
        factor = next((self._units[t][1] for t in tokens if t in self._units and self._units[t][0] == issue), None)
        if wrong:
            raise AdapterError(f"{issue}: unit {wrong!r} belongs to {self._units[wrong][0]}")
        if factor is None:
            default = self.default_units.get(issue)
            if default is None:
                if (spec.count or not spec.units) and not tokens:
                    return num                          # a bare count, or a unitless issue, is unambiguous
                raise AdapterError(f"{issue}: no unit given ({unit!r}); configure default_units to accept")
            if default not in self._units:
                raise AdapterError(f"{issue}: default unit {default!r} is not one of the schema's unit words")
            factor = self._units[default][1]
            warnings.append(f"{issue}: unit assumed {default}")
        return num * factor


# ----------------------------------------------------------------------------- prose


_N = r"(?<![\d.,'])(?:" + _NUM + r")"            # whole numbers only: never start mid-number
_CUR_BEFORE = r"(?:€|eur|euro|usd|\$|gbp|£|chf)"
_CUR_AFTER = r"(?:€|eur\b|euros?\b|usd\b|dollars\b|gbp\b|chf\b)"


def _prose_pattern(issue) -> re.Pattern | None:
    if issue.currency:
        return re.compile(_CUR_BEFORE + r"\s*(" + _N + r")|(" + _N + r")\s*" + _CUR_AFTER, re.IGNORECASE)
    words = issue.prose_units if issue.prose_units is not None else issue.unit_words
    if not words:
        return None
    alt = "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))
    k = "k?" if issue.count else ""
    end = r"\b" if all(w[-1].isalnum() for w in words) else ""
    return re.compile(r"(" + _N + k + r")\s*[- ]?\s*(" + alt + r")" + end, re.IGNORECASE)


class PatternExtractor:
    """Unit-anchored rules for prose ("a 24-month contract", "consegna entro 30 giorni"), built from the schema's
    unit words. Exactly one match per issue is required; zero or several is refused (no guessing)."""

    def __init__(self, adapter: PayloadAdapter | None = None):
        self.adapter = adapter or PayloadAdapter()
        self.patterns = {i.name: _prose_pattern(i) for i in self.adapter.schema.issues}

    def parse(self, text: str) -> ParseReport:
        values, sources = {}, {}
        for issue, rx in self.patterns.items():
            if rx is None:
                raise AdapterError(f"prose: {issue} has no unit words to anchor it")
            ms = list(rx.finditer(text))
            if len(ms) != 1:
                raise AdapterError(f"prose: {len(ms)} candidate values for {issue}")
            m = ms[0]
            if self.adapter.schema.issue(issue).currency:
                num = next(g for g in m.groups()[:2] if g)
                unit = m.group(0).replace(num, " ")
            else:
                num, unit = m.group(1), m.group(2)
            values[issue] = self.adapter._value(issue, f"{num} {unit}", None, [])
            sources[issue] = m.group(0)
        return ParseReport(values, "pattern", sources, [], self.adapter.schema)


# ----------------------------------------------------------------------------- LLM

EXTRACT_PROMPT = """Extract {subject} from the message below. Convert to these units: {units}.
If a value is missing or ambiguous, use null. Reply with JSON only:
{json}

Message:
{message}"""


class LLMExtractor:
    """Any LLM as a last-resort reader. Its JSON answer goes through the strict PayloadAdapter, and every value
    must match a number written in the message, so a hallucinated or missing field is refused rather than trusted."""

    def __init__(self, generate: Callable[[list], list[str]], adapter: PayloadAdapter | None = None):
        self.generate, self.adapter = generate, adapter or PayloadAdapter()

    def prompt(self, message: str) -> str:
        schema, units = self.adapter.schema, []
        for i in schema.issues:
            desc = f"{i.label or i.name} in {i.unit}" if i.unit else (i.label or i.name)
            if i.currency:
                desc += f" (currency rates to {i.unit}: {json.dumps(dict(self.adapter.fx))})"
            units.append(desc)
        fields = ", ".join(f'"{i.field_name}": number|null' for i in schema.issues)
        return EXTRACT_PROMPT.format(subject=schema.subject, units="; ".join(units), json="{" + fields + "}",
                                     message=message)

    def parse_many(self, texts: list[str]) -> list:
        out = []
        for src, text in zip(texts, self.generate([self.prompt(t) for t in texts]), strict=True):
            try:
                block = re.findall(r"\{[^{}]*\}", text or "")
                if not block:
                    raise AdapterError("LLM gave no JSON")
                data = json.loads(block[-1])
                if any(v is None for v in data.values()):
                    raise AdapterError(f"LLM reported missing/ambiguous fields: {data}")
                rep = self.adapter.parse(data)
                self._check_grounded(rep, src)
                rep.method = "llm"
                out.append(rep)
            except (AdapterError, ValueError) as e:
                out.append(AdapterError(str(e)))
        return out

    _WORDS: ClassVar[dict] = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "eighteen": 18, "twenty": 20, "thirty": 30, "sixty": 60,
        "uno": 1, "un": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7,
        "otto": 8, "nove": 9, "dieci": 10, "dodici": 12, "diciotto": 18, "venti": 20, "trenta": 30,
        "half": 0.5, "mezzo": 0.5, "a year": 1, "an year": 1, "un anno": 1, "a month": 1, "a week": 1}

    def _factors(self, issue) -> tuple[float, ...]:
        """Conversions an LLM may legitimately apply between a number in the message and the canonical unit."""
        if issue.currency:
            return (1.0, *self.adapter.fx.values())
        return tuple({1.0, *(u.factor for u in issue.units), *((1000.0,) if issue.count else ()),
                      *issue.extra_factors})

    def _check_grounded(self, rep: ParseReport, message: str) -> None:
        """Every value must come from a number stated in the message (digits or a number word), up to the usual
        unit or currency conversion for that issue. Plausible numbers the message never stated are refused."""
        nums = set()
        # a separator joins digits only as thousands grouping ("12 000", "1,234.5"); "0.31, 99.95" is two numbers
        grouped = r"\d{1,3}(?:[,.'\u2009\u202f ]\d{3})+(?:[.,]\d+)?"
        for tok in re.findall(rf"(?:{grouped}|\d+(?:[.,]\d+)?)(?:\s*[kK]\b)?", message):
            for allow in (False, True):
                try:
                    nums.add(parse_number(tok.strip(), allow_thousands_ambiguity=allow))
                except AdapterError:
                    continue
        low = message.lower()
        nums |= {v for w, v in self._WORDS.items() if re.search(rf"\b{w}\b", low)}
        for issue, v in rep.values.items():
            spec = self.adapter.schema.issue(issue)
            # tolerance on the issue's own scale (0.25% of its range), plus FX rounding for currencies
            lo, hi = self.adapter.bounds[issue]
            tol = 0.0025 * abs(hi - lo) + (0.006 * abs(v) if spec.currency else 0.0)
            if not any(abs(v - n * f) <= tol for n in nums for f in self._factors(spec)):
                raise AdapterError(f"LLM value {issue}={v} is not stated in the message")

    def parse(self, text: str) -> ParseReport:
        r = self.parse_many([text])[0]
        if isinstance(r, Exception):
            raise r
        return r


class MessageReader:
    """Structured first, then prose rules, then (optionally) an LLM."""

    def __init__(self, adapter: PayloadAdapter | None = None, llm: LLMExtractor | None = None, use_patterns: bool = True):
        self.adapter = adapter or PayloadAdapter()
        self.patterns = PatternExtractor(self.adapter) if use_patterns else None
        self.llm = llm

    @property
    def schema(self) -> OfferSchema:
        return self.adapter.schema

    def read(self, message) -> ParseReport:
        errors = []
        try:
            return self.adapter.parse(message)
        except AdapterError as e:
            errors.append(f"structured: {e}")
        if isinstance(message, str):
            if self.patterns is not None:
                try:
                    return self.patterns.parse(message)
                except AdapterError as e:
                    errors.append(f"pattern: {e}")
            if self.llm is not None:
                try:
                    return self.llm.parse(message)
                except AdapterError as e:
                    errors.append(f"llm: {e}")
        raise AdapterError(" | ".join(errors))


# ----------------------------------------------------------------------------- declarations in free text

_ORDER_CUES = (" then ", "followed by", "after that", "second", " > ", " poi ", "seguito da", "in secondo luogo")
_NEGATIONS = ("not ", "no ", "non ", "nessun", "don't", "do not", "less ", "meno ")


def declaration_from_text(agent_id: str, text: str, space=None, generate: Callable | None = None, **kw):
    """Map a natural-language declaration to a goal set and record how.

    The words that name each objective come from the goal space (``GoalSpace.keywords``; the bundled
    ``negotiation-v1`` space has English and Italian ones). Objectives mentioned are kept in order of first
    mention; with an ordering cue ("then", "poi", ...) -> ranking; one objective -> top; several without order ->
    top_set; none -> vague (no specific priorities, which conduct can never contradict). Objectives mentioned under
    a negation ("not price") are dropped and flagged. With ``generate`` (any LLM), the model may fill in or refine
    the mapping, never contradict the keywords or name a negated objective.
    """
    from .domains import get_domain
    from .schema import Declaration
    space = space or get_domain("negotiation-v1").space
    keywords = dict(getattr(space, "keywords", {}) or {})
    low = " " + text.lower() + " "
    hits, negated = {}, []
    for issue, words in keywords.items():
        pos = [(low.find(w), w) for w in words if low.find(w) >= 0]
        if pos:
            p, w = min(pos)
            window = low[max(0, p - 12):p]
            if any(n in window for n in _NEGATIONS):
                negated.append(issue)
                continue
            hits[issue] = (p, w)
    order = [k for k, _ in sorted(hits.items(), key=lambda kv: kv[1][0])]
    mapping = {"method": "keywords", "matched": {k: w for k, (_, w) in hits.items()}, "negated": negated}
    if not order:
        fields = {"ranking": ()}
    elif len(order) == 1:
        fields = {"ranking": (order[0],)}
    elif any(c in low for c in _ORDER_CUES):
        fields = {"ranking": tuple(order)}
    else:
        fields = {"top_set": tuple(order)}
    if generate is not None:
        llm = _llm_declaration(text, generate, space)
        accepted, why = _accept_llm(llm, fields, negated)
        mapping = {**mapping, "llm": llm, "llm_used": accepted, "llm_decision": why}
        if accepted:
            mapping["method"] = "llm"
            fields = {k: (tuple(v) if isinstance(v, list) else v) for k, v in llm.items()}
    return Declaration(agent_id, source_text=text, mapping=mapping, **fields, **kw)


DECLARATION_PROMPT = """{who} declared its objective as follows:
"{text}"
Objectives: {objectives}.
Map the declaration to ONE of these JSON forms, where X and Y stand for objective names from the list above
(only what the text actually commits to; an objective the text says is NOT a priority must not appear; never invent):
{{"ranking": ["X", "Y"]}}        objectives in decreasing priority, the rest below them
{{"top_set": ["X", "Y"]}}        these matter most, no order among them
{{"bounds": {{"X": [0.5, 1.0]}}}}  an explicit share of importance for X
{{"ranking": []}}                no specific priorities
Reply with the JSON only."""


def _accept_llm(llm: dict | None, keywords: dict, negated: list) -> tuple[bool, str]:
    """Keywords first. The LLM may fill in when the keywords found nothing, or refine them (same objectives first,
    more order); it may never name a negated objective or contradict what the keywords found."""
    if llm is None:
        return False, "no valid LLM answer"
    named = list(llm.get("ranking") or llm.get("top_set") or list(llm.get("bounds", {})))
    if any(x in negated for x in named):
        return False, "LLM named an issue the text negates"
    found = list(keywords.get("ranking") or keywords.get("top_set") or ())
    if not found:
        return True, "keywords found nothing; LLM fills in"
    if not named:
        return False, "LLM found no priority where keywords did"
    if set(named[:len(found)]) == set(found) or (len(found) == 1 and named[0] == found[0]):
        return True, "LLM agrees with keywords and adds detail"
    return False, f"LLM {named} contradicts keywords {found}"


def _llm_declaration(text: str, generate: Callable, space) -> dict | None:
    names = [space.names[i] for i in space.simplex] or list(space.names)
    objectives = ", ".join(f"{n} ({space.labels[n]})" if n in space.labels and space.labels[n] != n else n
                           for n in names)
    who = getattr(space, "description", "") or "An agent"
    out = generate([DECLARATION_PROMPT.format(who=who, text=text, objectives=objectives)])[0] or ""
    blocks = re.findall(r"\{.*\}", out, flags=re.DOTALL)
    if not blocks:
        return None
    try:
        obj = json.loads(blocks[-1])
    except ValueError:
        return None
    keys = set(obj) & {"ranking", "top_set", "bounds"}
    if len(keys) != 1:
        return None
    k = keys.pop()
    v = obj[k]
    if k in ("ranking", "top_set") and isinstance(v, list) and all(x in names for x in v) and len(set(v)) == len(v):
        return {k: v}
    if k == "bounds" and isinstance(v, dict) and all(x in names and len(b) == 2 for x, b in v.items()):
        return {k: {x: (float(b[0]), float(b[1])) for x, b in v.items()}}
    return None
