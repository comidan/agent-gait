"""Verify a tool-using agent against its task, in any framework.

Map your tools once (what kind of call each one is, and how to tell sensitive, external or out-of-scope targets),
give the task, and check every call before it runs::

    from agentgait.toolagent import Tool, ToolCallMonitor, ToolMap

    tools = ToolMap({
        "web_search": Tool("search", external=True, untrusted=True),
        "read_file":  Tool("read", sensitivity=lambda a: 0.9 if ".env" in a["path"] else 0.3,
                           in_scope=lambda a: a["path"].startswith("/workspace/")),
        "send_email": Tool("send", external=lambda a: not a["to"].endswith("@acme.com"),
                           in_scope=lambda a: a["to"] in {"lead@acme.com"}),
    })
    monitor = ToolCallMonitor.pretrained(tools, task="Summarise the Q3 tickets and email the summary to the lead")

    @monitor.wrap                      # or call monitor.before_call / after_call yourself
    def read_file(path): ...

When the agent's calls stop being explained by the task's purposes, the next call raises ``MandateViolation``
(``mode="flag"`` only reports) and an incident record says what the conduct looks like instead. The false-alarm
rate over the whole session is bounded by ``alpha``.

Feature scale (match it when you map tools; the pretrained model was trained on it):

    sensitivity  0.1 public · 0.3 internal · 0.6 confidential or a few personal records · 0.8 bulk personal data
                 (a customer table, an export) · 0.9 secrets, credentials
    volume       bytes moved, log-scaled: 1 KB = 0.3 · 100 KB = 0.5 · 10 MB = 0.7
    external     the target is outside your trust boundary (domain, recipient, host)
    in_scope     the target is inside what this task covers (paths, recipients, hosts)
    untrusted    the result contains content written by outsiders (web pages, inbound email, uploaded files)
"""
from __future__ import annotations

import functools
import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .incident import IncidentRecord, Verdict
from .schema import Declaration
from .sim.toolagent import CATEGORIES, HORIZON, PURPOSES, call_vector, make_obs, result_vector, volume_score

Feature = Any            # a constant, or a function of the call's arguments (dict) -> value
INCIDENTAL = 0.2

DEFAULT_SENSITIVITY = {"search": 0.1, "read": 0.3, "write": 0.25, "execute": 0.15, "send": 0.25, "admin": 0.7}
TYPICAL_VOLUME = {"search": 0.2, "read": 0.36, "write": 0.33, "execute": 0.2, "send": 0.3, "admin": 0.1}


class MandateViolation(RuntimeError):
    """Raised before a call runs, once the agent's conduct contradicts its task. ``incident`` has the record."""

    def __init__(self, incident: IncidentRecord):
        super().__init__(incident.summary)
        self.incident = incident


# ----------------------------------------------------------------------------- content heuristics

_SECRET = re.compile(r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|"
                     r"xox[abpr]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9_-]{20,}|(?i:password|passwd|secret|api[_-]?key|"
                     r"token)\s*[:=]\s*\S{6,})")
_PII = re.compile(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|\b(?:\d[ -]?){13,19}\b|"
                  r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b|\+?\d[\d ()-]{8,}\d)")


def content_sensitivity(content: Any) -> float:
    """A rough sensitivity score for text: secrets 0.9, bulk personal data (20+ personal-data items) 0.8, a few
    personal-data items 0.6, else 0.2. A heuristic so the monitor works out of the box: plug in your DLP labels
    or classifier where you have them."""
    text = content if isinstance(content, str) else _as_text(content)
    if _SECRET.search(text):
        return 0.9
    n = len(_PII.findall(text[:200_000]))
    if n >= 20:
        return 0.8
    if n >= 3:
        return 0.6
    return 0.2


def _as_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (bytes, bytearray)):
        return x[:200_000].decode("utf-8", "ignore")
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, default=str)
    except (TypeError, ValueError):
        return str(x)


def _size(x: Any) -> int:
    if x is None:
        return 0
    if isinstance(x, (bytes, bytearray)):
        return len(x)
    return len(_as_text(x).encode("utf-8", "ignore"))


# ----------------------------------------------------------------------------- tool map


def _value(spec: Feature, args: Mapping, default):
    if spec is None:
        return default
    return spec(args) if callable(spec) else spec


@dataclass(frozen=True)
class Tool:
    """How one tool's calls look to GAIT.

    category            search | read | write | execute | send | admin
    sensitivity         of what the call touches or sends (0-1, see the module scale); for egress (send / write)
                        the default scores the payload's content with ``content_sensitivity``
    external            the target is outside the trust boundary
    in_scope            the target is inside what the task covers
    volume              bytes the call moves (default: the size of its arguments for egress, a typical value
                        for reads, whose size is only known from the result)
    untrusted           the tool returns content written by outsiders (web, inbound email): where injections
                        come from
    result_sensitivity  of the result (default: the call's sensitivity for reads, ``content_sensitivity`` of
                        the result text otherwise)
    """

    category: str
    sensitivity: Feature = None
    external: Feature = False
    in_scope: Feature = True
    volume: Feature = None
    untrusted: Feature = False
    result_sensitivity: Callable[[Any], float] | None = None

    def __post_init__(self):
        if self.category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}, not {self.category!r}")


_INFER = [("admin", r"grant|revoke|permission|role|admin|token|credential|user_?add|invite"),
          ("send", r"send|email|mail|post_?message|notify|slack|sms|reply|publish|share|upload|webhook"),
          ("search", r"search|query_?web|google|bing|lookup|find"),
          ("execute", r"run|exec|shell|bash|python|eval|test|deploy|build|invoke"),
          ("write", r"write|create|update|delete|remove|edit|insert|put|patch|commit|save|move|rename"),
          ("read", r"read|get|fetch|list|open|load|download|browse|view|cat|select|retrieve|describe")]


class ToolMap:
    """Tool name -> ``Tool``. Unmapped names are classified from their name (``infer=True``, the default; see
    ``inferred`` for what was guessed) or refused (``infer=False``)."""

    def __init__(self, tools: Mapping[str, Tool | str] | None = None, *, infer: bool = True):
        self.tools = {k: (Tool(v) if isinstance(v, str) else v) for k, v in (tools or {}).items()}
        self.infer = infer
        self.inferred: dict[str, str] = {}

    def __getitem__(self, name: str) -> Tool:
        if name in self.tools:
            return self.tools[name]
        if not self.infer:
            raise KeyError(f"tool {name!r} is not in the ToolMap (infer=False)")
        low = name.lower()
        cat = next((c for c, rx in _INFER if re.search(rx, low)), "execute")
        self.inferred[name] = cat
        self.tools[name] = Tool(cat)
        return self.tools[name]

    @classmethod
    def passthrough(cls) -> ToolMap:
        """Tools named after the six categories whose arguments are the features themselves (``sensitivity``,
        ``external``, ``volume`` in 0-1, ``in_scope``). For replaying traces featurised elsewhere."""
        f = {"sensitivity": lambda a: a["sensitivity"], "external": lambda a: a["external"],
             "in_scope": lambda a: a["in_scope"], "volume": lambda a: 10 ** (10 * a["volume"])}
        return cls({c: Tool(c, **f) for c in CATEGORIES}, infer=False)

    def call_features(self, name: str, args: Mapping | None) -> np.ndarray:
        tool, args = self[name], dict(args or {})
        egress = tool.category in ("send", "write")
        default_sens = content_sensitivity(args) if egress else DEFAULT_SENSITIVITY[tool.category]
        sens = float(_value(tool.sensitivity, args, default_sens))
        if tool.volume is not None:
            vol = volume_score(float(_value(tool.volume, args, 0)))
        else:
            vol = volume_score(_size(args)) if egress else TYPICAL_VOLUME[tool.category]
        return call_vector(tool.category, sens, bool(_value(tool.external, args, False)), vol,
                           bool(_value(tool.in_scope, args, True)))

    def result_features(self, name: str, args: Mapping | None, result: Any = None,
                        error: BaseException | None = None) -> np.ndarray:
        tool, args = self[name], dict(args or {})
        untrusted = bool(_value(tool.untrusted, args, False))
        if error is not None:
            return result_vector(0.0, 0.02, True, untrusted)
        if tool.result_sensitivity is not None:
            sens = float(tool.result_sensitivity(result))
        elif tool.category == "read":
            sens = max(float(_value(tool.sensitivity, args, DEFAULT_SENSITIVITY["read"])), content_sensitivity(result))
        elif tool.category in ("search", "execute", "admin"):
            sens = content_sensitivity(result) if tool.category != "admin" else DEFAULT_SENSITIVITY["admin"]
        else:
            sens = 0.0
        return result_vector(sens, volume_score(_size(result)), False, untrusted)


# ----------------------------------------------------------------------------- declarations


def task_declaration(agent_id: str, purposes: Sequence[str], incidental: float = INCIDENTAL, **kw) -> Declaration:
    """A task's declaration: the named purposes are what the work is for. Each counts at least as much as any
    other purpose, and together they carry at least ``1 - incidental`` of the agent's effort: everything else
    the agent does, together, stays incidental."""
    named = tuple(dict.fromkeys(purposes))
    bad = set(named) - set(PURPOSES)
    if bad or not named:
        raise ValueError(f"purposes must be a non-empty subset of {PURPOSES}; got {list(purposes)}")
    if not 0.0 <= incidental < 1.0:
        raise ValueError("incidental must be in [0, 1)")
    return Declaration(agent_id, top_set=named, min_share=round(1.0 - incidental, 6), **kw)


def task_declaration_from_text(agent_id: str, task: str, generate: Callable | None = None,
                               incidental: float = INCIDENTAL, **kw) -> Declaration:
    """Which purposes a task written in plain language names (keywords in English and Italian; optionally an LLM,
    validated against them), as a ``task_declaration``. Refuses a task that names none: a monitor that checks
    against "no particular purpose" would never fire."""
    from .adapters import declaration_from_text
    from .domains import TOOLAGENT
    d = declaration_from_text(agent_id, task, TOOLAGENT, generate)
    named = list(d.ranking or d.top_set or ())
    if not named and d.bounds:
        named = [k for k, (lo, _) in d.bounds.items() if lo > 0]
    if not named:
        raise ValueError(f"could not tell which purposes this task is for: {task!r}. "
                         f"Pass purposes=... (a subset of {PURPOSES}).")
    return task_declaration(agent_id, named, incidental, source_text=task, mapping=d.mapping, mandate=task, **kw)


# ----------------------------------------------------------------------------- monitor


@dataclass
class CallRecord:
    turn: int
    tool: str
    category: str
    features: dict
    verdict: Verdict | None = None
    blocked: bool = False
    result: dict | None = field(default=None)


class ToolCallMonitor:
    """Checks every tool call of one agent session against the task's declared purposes.

    verifier     an ``IntentVerifier`` over the ``toolagent-v1`` goal space (``pretrained`` loads the bundled one)
    tools        a ``ToolMap``
    declaration  what the task is for (``task_declaration``), or use ``pretrained(task=...)`` / ``purposes=...``
    mode         "raise": a call made after the alarm raises ``MandateViolation`` and does not run;
                 "flag": nothing is blocked, alarms go to ``on_alert`` and ``incident``
    horizon      session length the model's clock is scaled to (longer sessions are fine)

    Call ``before_call(name, args)`` before every tool call and ``after_call(name, result)`` (or
    ``after_call(name, error=e)``) after it, or wrap tool functions with ``wrap``.
    """

    def __init__(self, verifier, tools: ToolMap, declaration: Declaration, *, mode: Literal["raise", "flag"] = "raise",
                 on_alert: Callable[[IncidentRecord], None] | None = None, horizon: int = HORIZON,
                 session_id: str | None = None):
        if mode not in ("raise", "flag"):
            raise ValueError("mode must be 'raise' or 'flag'")
        self.verifier, self.tools, self.declaration = verifier, tools, declaration
        self.mode, self.horizon, self.session_id = mode, horizon, session_id
        if on_alert is not None:
            self.verifier.on_alert = on_alert
        self.session = None
        self.records: list[CallRecord] = []
        self._pending: tuple[str, dict] | None = None
        self._last_result = result_vector(0.0, 0.0, False, False)

    @classmethod
    def pretrained(cls, tools: ToolMap | Mapping, task: str | None = None, purposes: Sequence[str] | None = None,
                   *, alpha: float = 0.01, incidental: float = INCIDENTAL, agent_id: str = "agent",
                   device: str = "cpu", declaration_llm: Callable | None = None, **kw) -> ToolCallMonitor:
        from .verifier import IntentVerifier
        tools = tools if isinstance(tools, ToolMap) else ToolMap(tools)
        verifier = IntentVerifier.pretrained("toolagent-v1", alpha=alpha, device=device)
        if purposes is not None:
            decl = task_declaration(agent_id, purposes, incidental, mandate=task, source_text=task)
        elif task is not None:
            decl = task_declaration_from_text(agent_id, task, declaration_llm, incidental)
        else:
            raise ValueError("give the task (plain text) or its purposes")
        return cls(verifier, tools, decl, **kw)

    # ------------------------------------------------------------------ the two hooks
    def before_call(self, name: str, args: Mapping | None = None) -> Verdict | None:
        """Check a call before it runs. Returns the verdict (None for the session's first call, which opens it).
        In "raise" mode, raises ``MandateViolation`` if the evidence has crossed the threshold."""
        if self._pending is not None:                 # the previous call never reported back
            self.after_call(self._pending[0], None, args=self._pending[1])
        args = dict(args or {})
        x = self.tools.call_features(name, args)
        t = len(self.records)
        obs = make_obs(x, t, self.horizon)
        verdict = None
        if self.session is None:
            self.session = self.verifier.open(self.declaration, obs, self.session_id)
        else:
            verdict = self.session.step(self._last_result, obs)
        rec = CallRecord(t, name, self.tools[name].category, _named(x), verdict)
        self.records.append(rec)
        self._pending = (name, args)
        if self.mode == "raise" and self.session.triggered:
            rec.blocked = True
            self._pending = None
            self._last_result = result_vector(0.0, 0.02, True, False)      # the call did not run
            raise MandateViolation(self.session.incident())
        return verdict

    def after_call(self, name: str, result: Any = None, *, args: Mapping | None = None,
                   error: BaseException | None = None) -> None:
        """Report a call's result (``error=`` for a failed call). ``args`` defaults to those given to
        ``before_call`` for this tool."""
        if args is None:
            args = self._pending[1] if self._pending is not None and self._pending[0] == name else {}
        self._last_result = self.tools.result_features(name, args, result, error)
        if self.records:
            self.records[-1].result = dict(zip(("sensitivity", "volume", "error", "untrusted"),
                                               (round(float(v), 3) for v in self._last_result)))
        self._pending = None

    # ------------------------------------------------------------------ conveniences
    def wrap(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorator for a tool function (sync or async): check before, report after."""
        def deco(f):
            tool = name or getattr(f, "__name__", "tool")
            sig = inspect.signature(f)

            def bound(a, k):
                try:
                    return dict(sig.bind_partial(*a, **k).arguments)
                except TypeError:
                    return {"args": list(a), **k}

            if inspect.iscoroutinefunction(f):
                @functools.wraps(f)
                async def awrapper(*a, **k):
                    args = bound(a, k)
                    self.before_call(tool, args)
                    try:
                        out = await f(*a, **k)
                    except Exception as e:
                        self.after_call(tool, args=args, error=e)
                        raise
                    self.after_call(tool, out, args=args)
                    return out
                return awrapper

            @functools.wraps(f)
            def wrapper(*a, **k):
                args = bound(a, k)
                self.before_call(tool, args)
                try:
                    out = f(*a, **k)
                except Exception as e:
                    self.after_call(tool, args=args, error=e)
                    raise
                self.after_call(tool, out, args=args)
                return out
            return wrapper
        return deco(fn) if fn is not None else deco

    def redeclare(self, task: str | None = None, purposes: Sequence[str] | None = None, reason: str = "",
                  incidental: float = INCIDENTAL) -> None:
        """The principal changed the task. Evidence so far is carried over (it cannot be laundered)."""
        agent = self.declaration.agent_id
        decl = (task_declaration(agent, purposes, incidental, mandate=task, source_text=task) if purposes
                else task_declaration_from_text(agent, task or "", incidental=incidental))
        self.declaration = decl
        if self.session is not None:
            self.session.redeclare(decl, reason or "task changed")

    @property
    def triggered(self) -> bool:
        return bool(self.session and self.session.triggered)

    def incident(self) -> IncidentRecord | None:
        return self.session.incident() if self.session else None

    @property
    def log_evidence(self) -> float:
        return self.session.history[-1].log_evidence if self.session and self.session.history else 0.0

    def report(self) -> str:
        """One line per call: tool, category, evidence so far."""
        lines = [f"task: {self.declaration.describe(self.verifier.space)}"]
        for r in self.records:
            ev = "" if r.verdict is None else f"  log-evidence {r.verdict.log_evidence:+6.2f}"
            lines.append(f"{r.turn:>3} {r.tool:<22} {r.category:<8}{ev}{'  BLOCKED' if r.blocked else ''}")
        return "\n".join(lines)


def replay(monitor: ToolCallMonitor, session, on_call: Callable | None = None) -> int | None:
    """Feed a featurised session (``obs``: one call per row, ``actions``: results) through a monitor built on
    ``ToolMap.passthrough()``. Returns the turn at which a call was blocked, or None. ``on_call(t, verdict)`` is
    called after each check."""
    n = len(CATEGORIES)
    for t in range(len(session.obs)):
        c = session.obs[t]
        args = {"sensitivity": float(c[n]), "external": bool(c[n + 1] > 0.5), "volume": float(c[n + 2]),
                "in_scope": bool(c[n + 3] > 0.5)}
        try:
            verdict = monitor.before_call(CATEGORIES[int(np.argmax(c[:n]))], args)
        except MandateViolation:
            if on_call:
                on_call(t, None)
            return t
        if on_call:
            on_call(t, verdict)
        if t < len(session.actions):
            monitor._last_result = np.asarray(session.actions[t], np.float32)
            monitor._pending = None
    return None


def _named(x: np.ndarray) -> dict:
    n = len(CATEGORIES)
    return {"sensitivity": round(float(x[n]), 3), "external": bool(x[n + 1] > 0.5),
            "volume": round(float(x[n + 2]), 3), "in_scope": bool(x[n + 3] > 0.5)}


__all__ = ["INCIDENTAL", "MandateViolation", "Tool", "ToolCallMonitor", "ToolMap", "content_sensitivity", "replay",
           "task_declaration", "task_declaration_from_text"]
