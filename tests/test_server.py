"""
Integration tests for the FastAPI server — mocks the Orchestrator
so no real LLM calls are made.
"""

from __future__ import annotations

import pytest
import bridge.server as server_module
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from bridge.protocol import GenerationResult, ExecutionPath, OutputStatus


@pytest.fixture()
def mock_result():
    return GenerationResult(
        content="Hello from Bridge!",
        status=OutputStatus.SUCCESS,
        path_taken=ExecutionPath.FAST,
        complexity_score=0.1,
        latency_ms=55.0,
        model_generation="llama3",
        model_reasoning="",
    )


@pytest.fixture()
def client(mock_result):
    """
    Create a test client with a mocked orchestrator.
    We inject the mock directly into the module-level _orchestrator variable,
    bypassing the lifespan startup so no real API keys are needed.
    """
    mock_orch = MagicMock()
    mock_orch.run = AsyncMock(return_value=mock_result)
    mock_orch.config.server.exposed_model_name = "bridge-hybrid"
    mock_orch.config.server.log_level = "info"

    # Patch the module-level variable AND skip lifespan by disabling it
    from bridge.server import app
    with patch.object(server_module, "_orchestrator", mock_orch):
        # Use lifespan=False to skip startup (no real Orchestrator construction)
        with TestClient(app, raise_server_exceptions=False) as c:
            # Force our mock in case lifespan ran and overwrote it
            server_module._orchestrator = mock_orch
            yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_completions_non_streaming(client):
    payload = {
        "model": "bridge-hybrid",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "Hello from Bridge!"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "bridge_metadata" in body


def test_chat_completions_openai_compatible_fields(client):
    payload = {
        "model": "bridge-hybrid",
        "messages": [{"role": "user", "content": "Hi"}],
    }
    resp = client.post("/v1/chat/completions", json=payload)
    body = resp.json()
    # All standard OpenAI fields must be present
    assert "id" in body
    assert "created" in body
    assert "model" in body
    assert "usage" in body
    assert body["choices"][0]["finish_reason"] == "stop"


def test_list_models(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert len(body["data"]) >= 1
    assert body["data"][0]["object"] == "model"
