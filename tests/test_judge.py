"""Unit tests for Judge synchronous checks (no LLM calls)."""

import pytest
from bridge.config import BridgeConfig, OrchestratorConfig
from bridge.judge import Judge


def _make_judge(enable: bool = True, backend: str = "local") -> Judge:
    cfg = BridgeConfig()
    cfg.orchestrator.enable_judge = enable
    cfg.orchestrator.judge_backend = backend
    # Point to localhost so client construction doesn't fail
    cfg.generation.base_url = "http://localhost:11434/v1"
    cfg.generation.api_key = "test"
    cfg.generation.model = "test"
    cfg.reasoning.base_url = "http://localhost:11434/v1"
    cfg.reasoning.api_key = "test"
    cfg.reasoning.model = "test"
    return Judge(cfg)


def test_non_empty_passes():
    judge = _make_judge()
    result = judge._check_non_empty("This is a perfectly valid response with enough content.")
    assert result.passed


def test_non_empty_fails_on_short():
    judge = _make_judge()
    result = judge._check_non_empty("ok")
    assert not result.passed
    assert result.strategy == "non_empty"


def test_sentinel_leakage_detected():
    judge = _make_judge()
    content = "Here is the answer. <<EXPAND: something>> more text."
    result = judge._check_no_sentinel_leakage(content)
    assert not result.passed
    assert result.strategy == "sentinel_leakage"


def test_no_sentinel_leakage_clean():
    judge = _make_judge()
    content = "Here is the answer with no sentinels."
    result = judge._check_no_sentinel_leakage(content)
    assert result.passed


def test_python_syntax_valid():
    judge = _make_judge()
    code = "def hello():\n    return 'world'\n"
    result = judge._check_python_syntax(code)
    assert result.passed


def test_python_syntax_invalid():
    judge = _make_judge()
    code = "def hello(:\n    return 'world'\n"
    result = judge._check_python_syntax(code)
    assert not result.passed
    assert result.strategy == "python_syntax"


def test_python_syntax_with_fence():
    judge = _make_judge()
    code = "```python\ndef foo():\n    pass\n```"
    result = judge._check_python_syntax(code)
    assert result.passed


def test_looks_like_python():
    judge = _make_judge()
    assert judge._looks_like_python("def my_func():\n    pass")
    assert judge._looks_like_python("```python\nclass Foo:\n    pass\n```")
    assert not judge._looks_like_python("The capital of France is Paris.")
