from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse

from . import schemas
from .agent import AgentError, run_agent
from .auth import require_user
from .db import Database


load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.environ.get("API_AGENT_DB_PATH", "db.sqlite3")
    db = Database(db_path)
    await db.connect()
    await db.init_schema()
    app.state.db = db
    try:
        yield
    finally:
        await db.close()


app = FastAPI(
    title="Simple Agent API",
    version="0.1.0",
    description=(
        "Per-user persistent agent. Authenticate every request with two headers:\n"
        "  - `X-Auth-Token: <shared secret>` (env var `API_AGENT_AUTH_TOKEN`)\n"
        "  - `X-User-Id: <user identifier>`\n\n"
        "The user brings their own LLM and external Streamable HTTP MCPs. "
        "A built-in arithmetic MCP (multiply_by_two, divide) can be enabled "
        "per chat without any extra configuration."
    ),
    lifespan=lifespan,
)


def get_db(request: Request) -> Database:
    return request.app.state.db


# --------------------------------------------------------------------------- #
# LLM configs
# --------------------------------------------------------------------------- #

@app.post(
    "/llm-configs",
    response_model=schemas.LlmConfigOut,
    status_code=status.HTTP_201_CREATED,
    tags=["llm-configs"],
)
async def create_llm_config(
    payload: schemas.LlmConfigCreate,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> schemas.LlmConfigOut:
    cur = await db.execute(
        "INSERT INTO llm_configs (user_id, name, base_url, api_key, model) "
        "VALUES (?, ?, ?, ?, ?)",
        (user_id, payload.name, payload.base_url, payload.api_key, payload.model),
    )
    return schemas.LlmConfigOut(
        id=cur.lastrowid,
        name=payload.name,
        base_url=payload.base_url,
        model=payload.model,
    )


@app.get(
    "/llm-configs",
    response_model=list[schemas.LlmConfigOut],
    tags=["llm-configs"],
)
async def list_llm_configs(
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> list[schemas.LlmConfigOut]:
    rows = await db.fetch_all(
        "SELECT id, name, base_url, model FROM llm_configs WHERE user_id=? ORDER BY id",
        (user_id,),
    )
    return [schemas.LlmConfigOut(**dict(r)) for r in rows]


@app.delete(
    "/llm-configs/{llm_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["llm-configs"],
)
async def delete_llm_config(
    llm_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> None:
    cur = await db.execute(
        "DELETE FROM llm_configs WHERE id=? AND user_id=?",
        (llm_id, user_id),
    )
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="LLM config not found")


# --------------------------------------------------------------------------- #
# MCP configs
# --------------------------------------------------------------------------- #

@app.post(
    "/mcp-configs",
    response_model=schemas.McpConfigOut,
    status_code=status.HTTP_201_CREATED,
    tags=["mcp-configs"],
)
async def create_mcp_config(
    payload: schemas.McpConfigCreate,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> schemas.McpConfigOut:
    cur = await db.execute(
        "INSERT INTO mcp_configs (user_id, name, url, token) VALUES (?, ?, ?, ?)",
        (user_id, payload.name, payload.url, payload.token),
    )
    return schemas.McpConfigOut(id=cur.lastrowid, name=payload.name, url=payload.url)


@app.get(
    "/mcp-configs",
    response_model=list[schemas.McpConfigOut],
    tags=["mcp-configs"],
)
async def list_mcp_configs(
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> list[schemas.McpConfigOut]:
    rows = await db.fetch_all(
        "SELECT id, name, url FROM mcp_configs WHERE user_id=? ORDER BY id",
        (user_id,),
    )
    return [schemas.McpConfigOut(**dict(r)) for r in rows]


@app.delete(
    "/mcp-configs/{mcp_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["mcp-configs"],
)
async def delete_mcp_config(
    mcp_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> None:
    cur = await db.execute(
        "DELETE FROM mcp_configs WHERE id=? AND user_id=?",
        (mcp_id, user_id),
    )
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="MCP config not found")


# --------------------------------------------------------------------------- #
# Chats
# --------------------------------------------------------------------------- #

@app.post(
    "/chats",
    response_model=schemas.ChatOut,
    status_code=status.HTTP_201_CREATED,
    tags=["chats"],
)
async def create_chat(
    payload: schemas.ChatCreate,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> schemas.ChatOut:
    llm = await db.fetch_one(
        "SELECT id FROM llm_configs WHERE id=? AND user_id=?",
        (payload.llm_config_id, user_id),
    )
    if not llm:
        raise HTTPException(status_code=400, detail="Unknown llm_config_id")
    cur = await db.execute(
        "INSERT INTO chats (user_id, title, llm_config_id, builtin_arithmetic) "
        "VALUES (?, ?, ?, ?)",
        (user_id, payload.title, payload.llm_config_id, int(payload.builtin_arithmetic)),
    )
    return schemas.ChatOut(
        id=cur.lastrowid,
        title=payload.title,
        llm_config_id=payload.llm_config_id,
        builtin_arithmetic=payload.builtin_arithmetic,
    )


@app.get("/chats", response_model=list[schemas.ChatOut], tags=["chats"])
async def list_chats(
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> list[schemas.ChatOut]:
    rows = await db.fetch_all(
        "SELECT id, title, llm_config_id, builtin_arithmetic "
        "FROM chats WHERE user_id=? ORDER BY id",
        (user_id,),
    )
    return [
        schemas.ChatOut(
            id=r["id"],
            title=r["title"],
            llm_config_id=r["llm_config_id"],
            builtin_arithmetic=bool(r["builtin_arithmetic"]),
        )
        for r in rows
    ]


@app.get("/chats/{chat_id}", response_model=schemas.ChatOut, tags=["chats"])
async def get_chat(
    chat_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> schemas.ChatOut:
    row = await db.fetch_one(
        "SELECT id, title, llm_config_id, builtin_arithmetic "
        "FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not row:
        raise HTTPException(status_code=404, detail="Chat not found")
    return schemas.ChatOut(
        id=row["id"],
        title=row["title"],
        llm_config_id=row["llm_config_id"],
        builtin_arithmetic=bool(row["builtin_arithmetic"]),
    )


# --------------------------------------------------------------------------- #
# Chat <-> MCP linkage
# --------------------------------------------------------------------------- #

@app.get("/chats/{chat_id}/mcps", response_model=schemas.ChatMcps, tags=["chat-mcps"])
async def list_chat_mcps(
    chat_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> schemas.ChatMcps:
    chat = await db.fetch_one(
        "SELECT id, builtin_arithmetic FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    rows = await db.fetch_all(
        "SELECT mc.id, mc.name, mc.url FROM chat_mcps cm "
        "JOIN mcp_configs mc ON mc.id = cm.mcp_config_id "
        "WHERE cm.chat_id=? ORDER BY mc.id",
        (chat_id,),
    )
    return schemas.ChatMcps(
        mcps=[schemas.McpConfigOut(**dict(r)) for r in rows],
        builtin_arithmetic=bool(chat["builtin_arithmetic"]),
    )


@app.post(
    "/chats/{chat_id}/mcps",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["chat-mcps"],
)
async def attach_mcp(
    chat_id: int,
    payload: schemas.McpAttach,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> None:
    chat = await db.fetch_one(
        "SELECT id FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    mcp = await db.fetch_one(
        "SELECT id FROM mcp_configs WHERE id=? AND user_id=?",
        (payload.mcp_config_id, user_id),
    )
    if not mcp:
        raise HTTPException(status_code=400, detail="Unknown mcp_config_id")
    await db.execute(
        "INSERT OR IGNORE INTO chat_mcps (chat_id, mcp_config_id) VALUES (?, ?)",
        (chat_id, payload.mcp_config_id),
    )


@app.delete(
    "/chats/{chat_id}/mcps/{mcp_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["chat-mcps"],
)
async def detach_mcp(
    chat_id: int,
    mcp_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> None:
    chat = await db.fetch_one(
        "SELECT id FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    await db.execute(
        "DELETE FROM chat_mcps WHERE chat_id=? AND mcp_config_id=?",
        (chat_id, mcp_id),
    )


@app.put(
    "/chats/{chat_id}/builtin-arithmetic",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["chat-mcps"],
)
async def set_builtin_arithmetic(
    chat_id: int,
    payload: schemas.BuiltinToggle,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> None:
    cur = await db.execute(
        "UPDATE chats SET builtin_arithmetic=? WHERE id=? AND user_id=?",
        (int(payload.enabled), chat_id, user_id),
    )
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Chat not found")


# --------------------------------------------------------------------------- #
# Messages and the agent loop
# --------------------------------------------------------------------------- #

def _row_to_message_out(row) -> schemas.MessageOut:
    return schemas.MessageOut(
        id=row["id"],
        role=row["role"],
        content=row["content"],
        name=row["name"],
        tool_call_id=row["tool_call_id"],
        tool_calls=json.loads(row["tool_calls"]) if row["tool_calls"] else None,
    )


@app.get(
    "/chats/{chat_id}/messages",
    response_model=list[schemas.MessageOut],
    tags=["messages"],
)
async def list_messages(
    chat_id: int,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
) -> list[schemas.MessageOut]:
    chat = await db.fetch_one(
        "SELECT id FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    rows = await db.fetch_all(
        "SELECT id, role, content, name, tool_call_id, tool_calls "
        "FROM chat_messages WHERE chat_id=? ORDER BY id",
        (chat_id,),
    )
    return [_row_to_message_out(r) for r in rows]


@app.post(
    "/chats/{chat_id}/messages",
    tags=["messages"],
    responses={
        200: {"model": schemas.AgentReplyOk},
        409: {"model": schemas.AgentReplyError},
    },
)
async def post_message(
    chat_id: int,
    payload: schemas.MessageCreate,
    user_id: str = Depends(require_user),
    db: Database = Depends(get_db),
):
    chat = await db.fetch_one(
        "SELECT id FROM chats WHERE id=? AND user_id=?",
        (chat_id, user_id),
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")

    await db.execute(
        "INSERT INTO chat_messages (chat_id, role, content) VALUES (?, ?, ?)",
        (chat_id, "user", payload.content),
    )

    try:
        result = await run_agent(db, user_id, chat_id)
    except AgentError as exc:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "status": "error",
                "error": str(exc),
                "completions_used": exc.completions_used,
            },
        )

    last = await db.fetch_one(
        "SELECT id, role, content, name, tool_call_id, tool_calls "
        "FROM chat_messages WHERE chat_id=? AND role='assistant' "
        "ORDER BY id DESC LIMIT 1",
        (chat_id,),
    )
    return {
        "status": "ok",
        "message": _row_to_message_out(last).model_dump() if last else None,
        "completions_used": result.completions_used,
    }


# --------------------------------------------------------------------------- #
# Health / entrypoint
# --------------------------------------------------------------------------- #

@app.get("/health", tags=["meta"])
async def health() -> dict[str, str]:
    return {"status": "ok"}


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", os.environ.get("API_AGENT_PORT", "8000")))
    uvicorn.run("api_agent.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
