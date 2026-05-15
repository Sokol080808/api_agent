from __future__ import annotations

from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client


BUILTIN_MARKER = "__builtin__"


BUILTIN_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "multiply_by_two",
            "description": "Multiply a single number by two and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "The number to multiply by two."}
                },
                "required": ["x"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "Divide first number `a` by second number `b` and return the result.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "Dividend."},
                    "b": {"type": "number", "description": "Divisor (must be non-zero)."},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
]


def call_builtin(name: str, args: dict[str, Any]) -> Any:
    if name == "multiply_by_two":
        return args["x"] * 2
    if name == "divide":
        if args["b"] == 0:
            raise ValueError("Division by zero")
        return args["a"] / args["b"]
    raise ValueError(f"Unknown builtin tool: {name}")


class McpRegistry:
    """Aggregates tool definitions from the built-in arithmetic MCP and remote
    Streamable HTTP MCPs configured by the user. Snapshots are taken once per
    agent iteration so the tool list does not change mid-iteration."""

    def __init__(self) -> None:
        self._builtin_enabled = False
        self._exit_stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tool_owner: dict[str, str] = {}
        self._openai_tool_defs: list[dict[str, Any]] = []
        self._closed = False

    def register_builtin(self) -> None:
        if self._builtin_enabled:
            return
        self._builtin_enabled = True
        for tool in BUILTIN_TOOL_DEFS:
            self._openai_tool_defs.append(tool)
            self._tool_owner[tool["function"]["name"]] = BUILTIN_MARKER

    async def register_remote(self, name: str, url: str, token: str) -> None:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        ctx = streamablehttp_client(url, headers=headers)
        read, write, _ = await self._exit_stack.enter_async_context(ctx)
        session = await self._exit_stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        tools_resp = await session.list_tools()
        self._sessions[name] = session
        for tool in tools_resp.tools:
            tool_name = tool.name
            if tool_name in self._tool_owner:
                tool_name = f"{name}__{tool.name}"
            self._tool_owner[tool_name] = name
            self._openai_tool_defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema or {"type": "object", "properties": {}},
                    },
                }
            )

    def openai_tools(self) -> list[dict[str, Any]]:
        return list(self._openai_tool_defs)

    async def call(self, tool_name: str, args: dict[str, Any]) -> str:
        if tool_name not in self._tool_owner:
            raise ValueError(f"Unknown tool: {tool_name}")
        owner = self._tool_owner[tool_name]
        if owner == BUILTIN_MARKER:
            result = call_builtin(tool_name, args)
            return str(result)
        session = self._sessions[owner]
        # If we renamed the tool with the prefix, strip it back for the remote call.
        remote_tool_name = tool_name
        prefix = f"{owner}__"
        if remote_tool_name.startswith(prefix):
            remote_tool_name = remote_tool_name[len(prefix):]
        result = await session.call_tool(remote_tool_name, arguments=args)
        parts: list[str] = []
        for piece in result.content:
            text = getattr(piece, "text", None)
            if text is not None:
                parts.append(text)
        return "\n".join(parts) if parts else "(empty tool result)"

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._exit_stack.aclose()
