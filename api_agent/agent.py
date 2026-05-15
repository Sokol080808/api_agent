from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from .db import Database
from .mcp_tools import McpRegistry


MAX_COMPLETIONS_PER_ITERATION = 10
MAX_CONSECUTIVE_TOOL_CALLS = 2


class AgentError(Exception):
    def __init__(self, message: str, completions_used: int = 0) -> None:
        super().__init__(message)
        self.completions_used = completions_used


@dataclass
class AgentResult:
    completions_used: int


def _row_to_openai_message(row: Any) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": row["role"]}
    if row["role"] == "tool":
        msg["content"] = row["content"] or ""
        if row["tool_call_id"]:
            msg["tool_call_id"] = row["tool_call_id"]
        if row["name"]:
            msg["name"] = row["name"]
        return msg
    if row["role"] == "assistant":
        msg["content"] = row["content"]
        if row["tool_calls"]:
            msg["tool_calls"] = json.loads(row["tool_calls"])
        return msg
    msg["content"] = row["content"] or ""
    return msg


async def _load_history(db: Database, chat_id: int) -> list[dict[str, Any]]:
    rows = await db.fetch_all(
        "SELECT role, content, name, tool_call_id, tool_calls "
        "FROM chat_messages WHERE chat_id=? ORDER BY id",
        (chat_id,),
    )
    return [_row_to_openai_message(r) for r in rows]


async def _build_registry(db: Database, chat_id: int, builtin: bool) -> McpRegistry:
    registry = McpRegistry()
    if builtin:
        registry.register_builtin()
    rows = await db.fetch_all(
        "SELECT mc.name AS name, mc.url AS url, mc.token AS token "
        "FROM chat_mcps cm JOIN mcp_configs mc ON mc.id = cm.mcp_config_id "
        "WHERE cm.chat_id=?",
        (chat_id,),
    )
    for r in rows:
        try:
            await registry.register_remote(r["name"], r["url"], r["token"])
        except Exception as exc:
            await registry.aclose()
            raise AgentError(f"Failed to connect to MCP '{r['name']}': {exc}") from exc
    return registry


async def run_agent(db: Database, user_id: str, chat_id: int) -> AgentResult:
    chat = await db.fetch_one(
        "SELECT id, llm_config_id, builtin_arithmetic FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise AgentError("Chat not found")

    llm = await db.fetch_one(
        "SELECT base_url, api_key, model FROM llm_configs WHERE id=? AND user_id=?",
        (chat["llm_config_id"], user_id),
    )
    if not llm:
        raise AgentError("Chat references an LLM config that no longer exists")

    registry = await _build_registry(db, chat_id, bool(chat["builtin_arithmetic"]))
    tools = registry.openai_tools()

    messages = await _load_history(db, chat_id)

    client = AsyncOpenAI(base_url=llm["base_url"], api_key=llm["api_key"])

    last_tool_name: str | None = None
    consecutive_count = 0
    completions_used = 0

    try:
        while True:
            if completions_used >= MAX_COMPLETIONS_PER_ITERATION:
                raise AgentError(
                    f"Agent loop exceeded {MAX_COMPLETIONS_PER_ITERATION} completions",
                    completions_used=completions_used,
                )

            create_kwargs: dict[str, Any] = {
                "model": llm["model"],
                "messages": messages,
            }
            if tools:
                create_kwargs["tools"] = tools
                create_kwargs["tool_choice"] = "auto"

            response = await client.chat.completions.create(**create_kwargs)
            completions_used += 1

            assistant_msg = response.choices[0].message
            tool_calls = assistant_msg.tool_calls or []
            tool_calls_payload: list[dict[str, Any]] | None = None
            if tool_calls:
                tool_calls_payload = [tc.model_dump(exclude_none=True) for tc in tool_calls]

            await db.execute(
                "INSERT INTO chat_messages (chat_id, role, content, tool_calls) VALUES (?, ?, ?, ?)",
                (
                    chat_id,
                    "assistant",
                    assistant_msg.content,
                    json.dumps(tool_calls_payload) if tool_calls_payload else None,
                ),
            )
            assistant_history_msg: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_msg.content,
            }
            if tool_calls_payload:
                assistant_history_msg["tool_calls"] = tool_calls_payload
            messages.append(assistant_history_msg)

            if not tool_calls:
                return AgentResult(completions_used=completions_used)

            for tc in tool_calls:
                tname = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                if tname == last_tool_name:
                    consecutive_count += 1
                else:
                    last_tool_name = tname
                    consecutive_count = 1

                if consecutive_count > MAX_CONSECUTIVE_TOOL_CALLS:
                    raise AgentError(
                        f"Tool '{tname}' was called more than "
                        f"{MAX_CONSECUTIVE_TOOL_CALLS} times consecutively",
                        completions_used=completions_used,
                    )

                try:
                    tool_result = await registry.call(tname, args)
                except Exception as exc:
                    tool_result = f"Tool error: {exc}"

                await db.execute(
                    "INSERT INTO chat_messages "
                    "(chat_id, role, content, name, tool_call_id) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (chat_id, "tool", tool_result, tname, tc.id),
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tname,
                        "content": tool_result,
                    }
                )
    finally:
        await registry.aclose()
        await client.close()
