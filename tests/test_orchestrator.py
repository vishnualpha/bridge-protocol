"""Unit tests for Orchestrator complexity assessment and routing (no LLM calls)."""

import pytest
from bridge.orchestrator import _assess_complexity, _trim_to_window
from bridge.protocol import ExecutionPath


def test_simple_greeting_low_complexity():
    score, _ = _assess_complexity("hi there")
    assert score < 0.4


def test_implement_request_high_complexity():
    score, _ = _assess_complexity(
        "Implement a red-black tree in Python with insert, delete, and search."
    )
    assert score >= 0.4


def test_simple_question_low_complexity():
    score, _ = _assess_complexity("what is Python?")
    assert score < 0.4


def test_code_request_escalates():
    score, _ = _assess_complexity(
        "Write a Python function to parse a JSON file and return a dataframe."
    )
    assert score >= 0.4


def test_score_bounded():
    for query in ["", "hi", "x" * 1000, "implement the entire Linux kernel in Rust"]:
        score, _ = _assess_complexity(query)
        assert 0.0 <= score <= 1.0


def test_trim_to_window_preserves_system():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "word " * 1000},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "new question"},
    ]
    trimmed = _trim_to_window(messages, max_tokens=20)
    # System message always kept
    assert any(m["role"] == "system" for m in trimmed)
    # Most recent user message kept
    assert trimmed[-1]["content"] == "new question"
    # Long message dropped
    assert not any("word " * 100 in m.get("content", "") for m in trimmed)


def test_trim_to_window_short_messages_unchanged():
    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    trimmed = _trim_to_window(messages, max_tokens=500)
    assert len(trimmed) == 3
