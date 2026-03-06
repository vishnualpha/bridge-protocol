"""
Central configuration for Bridge Protocol.
All values can be overridden via environment variables or a .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    return int(os.environ.get(key, str(default)))


def _env_float(key: str, default: float) -> float:
    return float(os.environ.get(key, str(default)))


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key, str(default)).lower()
    return val in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# Reasoning Node  (cloud / large model)
# ---------------------------------------------------------------------------

@dataclass
class ReasoningNodeConfig:
    base_url: str = field(
        default_factory=lambda: _env("REASONING_BASE_URL", "https://api.openai.com/v1")
    )
    api_key: str = field(
        default_factory=lambda: _env("REASONING_API_KEY", "")
    )
    model: str = field(
        default_factory=lambda: _env("REASONING_MODEL", "gpt-4o")
    )
    temperature: float = field(
        default_factory=lambda: _env_float("REASONING_TEMPERATURE", 0.2)
    )
    max_tokens: int = field(
        default_factory=lambda: _env_int("REASONING_MAX_TOKENS", 2048)
    )
    timeout: float = field(
        default_factory=lambda: _env_float("REASONING_TIMEOUT", 60.0)
    )


# ---------------------------------------------------------------------------
# Generation Node  (local / small model)
# ---------------------------------------------------------------------------

@dataclass
class GenerationNodeConfig:
    base_url: str = field(
        default_factory=lambda: _env("GENERATION_BASE_URL", "http://localhost:11434/v1")
    )
    api_key: str = field(
        default_factory=lambda: _env("GENERATION_API_KEY", "ollama")
    )
    model: str = field(
        default_factory=lambda: _env("GENERATION_MODEL", "llama3")
    )
    temperature: float = field(
        default_factory=lambda: _env_float("GENERATION_TEMPERATURE", 0.4)
    )
    max_tokens: int = field(
        default_factory=lambda: _env_int("GENERATION_MAX_TOKENS", 2048)
    )
    timeout: float = field(
        default_factory=lambda: _env_float("GENERATION_TIMEOUT", 120.0)
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class OrchestratorConfig:
    # Complexity score 0-1; below this → fast path (local only)
    complexity_threshold: float = field(
        default_factory=lambda: _env_float("COMPLEXITY_THRESHOLD", 0.4)
    )
    # Max local retries before falling back to Reasoning Node
    max_local_retries: int = field(
        default_factory=lambda: _env_int("MAX_LOCAL_RETRIES", 2)
    )
    # Whether to always attempt local first regardless of complexity
    always_try_local_first: bool = field(
        default_factory=lambda: _env_bool("ALWAYS_TRY_LOCAL_FIRST", False)
    )
    # Enable/disable the Judge verification loop
    enable_judge: bool = field(
        default_factory=lambda: _env_bool("ENABLE_JUDGE", True)
    )
    # Judge model: "local" uses generation node, "cloud" uses reasoning node
    judge_backend: str = field(
        default_factory=lambda: _env("JUDGE_BACKEND", "local")
    )
    # Enable asymmetric context management
    enable_sliding_window: bool = field(
        default_factory=lambda: _env_bool("ENABLE_SLIDING_WINDOW", True)
    )
    sliding_window_tokens: int = field(
        default_factory=lambda: _env_int("SLIDING_WINDOW_TOKENS", 2000)
    )
    # Sentinel marker injected into blueprints
    sentinel_open: str = field(
        default_factory=lambda: _env("SENTINEL_OPEN", "<<EXPAND:")
    )
    sentinel_close: str = field(
        default_factory=lambda: _env("SENTINEL_CLOSE", ">>")
    )


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

@dataclass
class ServerConfig:
    host: str = field(
        default_factory=lambda: _env("BRIDGE_HOST", "0.0.0.0")
    )
    port: int = field(
        default_factory=lambda: _env_int("BRIDGE_PORT", 8000)
    )
    # Model name exposed on /v1/models
    exposed_model_name: str = field(
        default_factory=lambda: _env("BRIDGE_MODEL_NAME", "bridge-hybrid")
    )
    log_level: str = field(
        default_factory=lambda: _env("LOG_LEVEL", "info")
    )


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class BridgeConfig:
    reasoning: ReasoningNodeConfig = field(default_factory=ReasoningNodeConfig)
    generation: GenerationNodeConfig = field(default_factory=GenerationNodeConfig)
    orchestrator: OrchestratorConfig = field(default_factory=OrchestratorConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def load_config() -> BridgeConfig:
    """Load config from environment (dotenv loaded by caller if needed)."""
    return BridgeConfig()
