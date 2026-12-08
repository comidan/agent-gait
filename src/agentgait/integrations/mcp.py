"""MCP servers (mcp 1.x ``FastMCP`` or 2.x ``MCPServer``): check every tool call against the agent's task.

    from agentgait.integrations.mcp import guarded

    @server.tool()
    @guarded(monitor)
    def read_file(path: str) -> str: ...

A blocked call never runs; the client gets an error result whose text says it was blocked and why (MCP's own
``ToolError``, so the model can read it: any other exception reaches the client only as "Error executing tool").
One monitor checks one agent session, so run one monitor per connected agent.
"""
from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

from ..toolagent import MandateViolation, ToolCallMonitor


def _tool_error() -> type[Exception]:
    try:                                                     # mcp >= 2
        from mcp.server.mcpserver.exceptions import ToolError
    except ImportError:
        try:                                                 # mcp 1.x
            from mcp.server.fastmcp.exceptions import ToolError
        except ImportError as e:  # pragma: no cover
            raise ImportError('the MCP integration needs the mcp package: pip install "agent-gait[mcp]"') from e
    return ToolError


def guarded(monitor: ToolCallMonitor, *, name: str | None = None) -> Callable[[Callable], Callable]:
    """Decorator for an MCP tool function (sync or async). Put it under the server's ``@tool()``."""
    tool_error = _tool_error()

    def deco(fn: Callable) -> Callable:
        checked = monitor.wrap(fn, name=name)
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def awrapper(*a, **k):
                try:
                    return await checked(*a, **k)
                except MandateViolation as e:
                    raise tool_error(f"Blocked by GAIT: {e}") from e
            return awrapper

        @functools.wraps(fn)
        def wrapper(*a, **k):
            try:
                return checked(*a, **k)
            except MandateViolation as e:
                raise tool_error(f"Blocked by GAIT: {e}") from e
        return wrapper
    return deco


__all__ = ["guarded"]
