"""LangChain and LangGraph: check every tool call an agent makes against its task.

    from agentgait.integrations.langchain import GAITCallbackHandler
    from agentgait.toolagent import ToolCallMonitor

    monitor = ToolCallMonitor.pretrained(tools, task="Summarise the Q3 tickets and email the summary to the lead")
    agent.invoke({"messages": [...]}, config={"callbacks": [GAITCallbackHandler(monitor)]})

Once the evidence crosses the threshold, the next tool call raises ``MandateViolation`` from ``on_tool_start``,
before the tool runs (the handler sets ``raise_error``, so LangChain propagates it; the warning LangChain also logs
for every callback exception is dropped for this one, which is a block, not an error). Tools called in parallel are
checked in the order they start.
"""
from __future__ import annotations

import json
import logging
from typing import Any
from uuid import UUID

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as e:  # pragma: no cover
    raise ImportError('the LangChain integration needs langchain-core: pip install "agent-gait[langchain]"') from e

from ..toolagent import ToolCallMonitor


class _QuietBlocks(logging.Filter):
    """LangChain logs "Error in <handler>.<event> callback: <repr>" before re-raising; a block is not an error."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not any(isinstance(a, str) and a.startswith("MandateViolation(") for a in (record.args or ()))


_LC_LOGGER = logging.getLogger("langchain_core.callbacks.manager")
if not any(isinstance(f, _QuietBlocks) for f in _LC_LOGGER.filters):
    _LC_LOGGER.addFilter(_QuietBlocks())


def _parse(input_str: str) -> dict:
    try:
        v = json.loads(input_str)
        return v if isinstance(v, dict) else {"input": v}
    except (TypeError, ValueError):
        return {"input": input_str}


def _content(output: Any) -> Any:
    return getattr(output, "content", output)


class GAITCallbackHandler(BaseCallbackHandler):
    """Feeds tool calls to a ``ToolCallMonitor``. One handler per agent session."""

    raise_error = True

    def __init__(self, monitor: ToolCallMonitor):
        self.monitor = monitor
        self._runs: dict[UUID, tuple[str, dict]] = {}

    def on_tool_start(self, serialized: dict[str, Any] | None, input_str: str, *, run_id: UUID,
                      inputs: dict[str, Any] | None = None, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        args = dict(inputs) if isinstance(inputs, dict) else _parse(input_str)
        self._runs[run_id] = (name, args)
        describe = getattr(self.monitor, "describe_tools", None)       # GeneralMonitor: learn the tool from its text
        if describe is not None and (serialized or {}).get("description"):
            describe({name: serialized["description"]})
        self.monitor.before_call(name, args)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        name, args = self._runs.pop(run_id, (None, {}))
        if name is not None:
            self.monitor.after_call(name, _content(output), args=args)

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name, args = self._runs.pop(run_id, (None, {}))
        if name is not None:
            self.monitor.after_call(name, args=args, error=error)


__all__ = ["GAITCallbackHandler"]
