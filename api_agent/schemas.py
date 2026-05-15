from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class LlmConfigCreate(BaseModel):
    name: str = Field(..., description="Human readable name for this LLM config")
    base_url: str = Field(..., description="OpenAI-compatible base URL")
    api_key: str = Field(..., description="API key (stored, not returned)")
    model: str = Field(..., description="Model identifier")


class LlmConfigOut(BaseModel):
    id: int
    name: str
    base_url: str
    model: str


class McpConfigCreate(BaseModel):
    name: str = Field(..., description="Human readable name for this MCP")
    url: str = Field(..., description="Streamable HTTP MCP endpoint URL")
    token: str = Field(..., description="Bearer token (stored, not returned)")


class McpConfigOut(BaseModel):
    id: int
    name: str
    url: str


class ChatCreate(BaseModel):
    title: str
    llm_config_id: int
    builtin_arithmetic: bool = False


class ChatOut(BaseModel):
    id: int
    title: str
    llm_config_id: int
    builtin_arithmetic: bool


class McpAttach(BaseModel):
    mcp_config_id: int


class BuiltinToggle(BaseModel):
    enabled: bool


class MessageCreate(BaseModel):
    content: str


class MessageOut(BaseModel):
    id: int
    role: str
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: Any | None = None


class ChatMcps(BaseModel):
    mcps: list[McpConfigOut]
    builtin_arithmetic: bool


class AgentReplyOk(BaseModel):
    status: str = "ok"
    message: MessageOut


class AgentReplyError(BaseModel):
    status: str = "error"
    error: str
    completions_used: int
