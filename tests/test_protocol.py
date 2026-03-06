"""Unit tests for protocol data structures — no LLM calls needed."""

import pytest
from bridge.protocol import Blueprint, SentinelZone, GenerationResult, ExecutionPath, OutputStatus


def test_blueprint_parses_sentinels():
    raw = "Intro\n<<EXPAND: write_intro>>\nMiddle\n<<EXPAND: write_body>>\nEnd"
    bp = Blueprint(raw=raw)
    assert len(bp.zones) == 2
    assert bp.zones[0].tag == "write_intro"
    assert bp.zones[1].tag == "write_body"
    assert bp.has_sentinels


def test_blueprint_no_sentinels():
    raw = "The answer is 42."
    bp = Blueprint(raw=raw)
    assert not bp.has_sentinels
    assert bp.all_expanded


def test_blueprint_compose():
    raw = "Header\n<<EXPAND: section_a>>\nFooter"
    bp = Blueprint(raw=raw)
    bp.zones[0].expanded = "This is section A content."
    result = bp.compose()
    assert "<<EXPAND:" not in result
    assert "This is section A content." in result
    assert "Header" in result
    assert "Footer" in result


def test_blueprint_compose_partial():
    raw = "A: <<EXPAND: aa>> B: <<EXPAND: bb>>"
    bp = Blueprint(raw=raw)
    bp.zones[0].expanded = "expanded_a"
    # zones[1] not expanded — should keep placeholder
    result = bp.compose()
    assert "expanded_a" in result
    assert "<<EXPAND: bb>>" in result


def test_generation_result_openai_format():
    result = GenerationResult(
        content="Hello world",
        status=OutputStatus.SUCCESS,
        path_taken=ExecutionPath.FAST,
        complexity_score=0.2,
        latency_ms=123.4,
    )
    response = result.to_openai_response(model_name="bridge-hybrid")
    assert response["object"] == "chat.completion"
    assert response["choices"][0]["message"]["content"] == "Hello world"
    assert response["choices"][0]["message"]["role"] == "assistant"
    assert "bridge_metadata" in response
    assert response["bridge_metadata"]["path"] == "fast"


def test_sentinel_custom_markers():
    raw = "Step 1: [[[GEN: step_one]]] Step 2: [[[GEN: step_two]]]"
    bp = Blueprint(raw=raw, sentinel_open="[[[GEN:", sentinel_close="]]]")
    assert len(bp.zones) == 2
    assert bp.zones[0].tag == "step_one"
    assert bp.zones[1].tag == "step_two"
