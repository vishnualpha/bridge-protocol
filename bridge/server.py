"""
Bridge Protocol — OpenAI-Compatible API Server

Drop-in replacement for the OpenAI API. Clients point their base_url here
and use their standard SDK — no code changes required on the client side.

Endpoints:
  GET  /v1/models
  POST /v1/chat/completions  (streaming + non-streaming)
  GET  /health
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import load_config
from .orchestrator import Orchestrator

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

_orchestrator: Optional[Orchestrator] = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global _orchestrator

    # Load dotenv if present
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    config = load_config()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.server.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    _orchestrator = Orchestrator(config)
    log.info(
        "Bridge Protocol server ready — model_name=%s reasoning=%s generation=%s",
        config.server.exposed_model_name,
        config.reasoning.model,
        config.generation.model,
    )
    yield
    log.info("Bridge Protocol server shutting down")


app = FastAPI(
    title="Bridge Protocol",
    description="Distributed Hybrid Inference — OpenAI-compatible API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response models (OpenAI-compatible)
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = "bridge-hybrid"
    messages: list[ChatMessage]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    # Pass-through fields (ignored by Bridge, kept for compatibility)
    top_p: Optional[float] = None
    n: Optional[int] = None
    stop: Optional[Any] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    user: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages_to_dicts(messages: list[ChatMessage]) -> list[dict]:
    return [{"role": m.role, "content": m.content} for m in messages]


def _make_chunk(
    content: str,
    model_name: str,
    request_id: str,
    finish_reason: Optional[str] = None,
) -> str:
    chunk = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content} if finish_reason is None else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


async def _stream_result(content: str, model_name: str) -> AsyncIterator[str]:
    """
    Simulate streaming by chunking the already-generated content.
    For true streaming, the orchestrator would need to yield tokens.
    """
    request_id = str(uuid.uuid4())
    chunk_size = 8  # words per chunk
    words = content.split(" ")

    for i in range(0, len(words), chunk_size):
        chunk_text = " ".join(words[i : i + chunk_size])
        if i + chunk_size < len(words):
            chunk_text += " "
        yield _make_chunk(chunk_text, model_name, request_id)
        await asyncio.sleep(0)  # yield control

    yield _make_chunk("", model_name, request_id, finish_reason="stop")
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "bridge-protocol"}


@app.get("/v1/models")
async def list_models() -> dict:
    from .config import load_config
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    cfg = load_config()
    model_name = cfg.server.exposed_model_name
    return {
        "object": "list",
        "data": [
            {
                "id": model_name,
                "object": "model",
                "created": 1700000000,
                "owned_by": "bridge-protocol",
                "permission": [],
                "root": model_name,
                "parent": None,
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest) -> Any:
    if _orchestrator is None:
        raise HTTPException(status_code=503, detail="Orchestrator not initialised")

    messages = _messages_to_dicts(request.messages)
    model_name = _orchestrator.config.server.exposed_model_name

    # Run the orchestrator
    try:
        result = await _orchestrator.run(messages)
    except Exception as exc:
        log.exception("Orchestrator error")
        raise HTTPException(status_code=500, detail=str(exc))

    if request.stream:
        return StreamingResponse(
            _stream_result(result.content, model_name),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    return JSONResponse(result.to_openai_response(model_name=model_name))


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import uvicorn
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from .config import load_config
    cfg = load_config()
    uvicorn.run(
        "bridge.server:app",
        host=cfg.server.host,
        port=cfg.server.port,
        log_level=cfg.server.log_level,
        reload=False,
    )


if __name__ == "__main__":
    main()
