"""
Core data structures for the Bridge Protocol.

Blueprint  — structured high-level plan produced by the Reasoning Node.
Sentinel   — expansion marker within a Blueprint.
RoutingDecision — result of the Orchestrator's complexity assessment.
GenerationResult — final expanded output with metadata.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

class ExecutionPath(str, Enum):
    FAST = "fast"        # Local only (no Reasoning Node)
    SLOW = "slow"        # Reasoning Node → Generation Node (blueprint path)
    CLOUD_ONLY = "cloud" # Reasoning Node only (fallback when local fails)


@dataclass
class RoutingDecision:
    path: ExecutionPath
    complexity_score: float          # 0.0 (trivial) – 1.0 (very complex)
    reasoning: str                   # Human-readable explanation
    estimated_tokens: int = 0


# ---------------------------------------------------------------------------
# Blueprint & Sentinels
# ---------------------------------------------------------------------------

@dataclass
class SentinelZone:
    """A single <<EXPAND:...>> region within the blueprint."""
    index: int
    tag: str                 # The hint text inside the sentinel, e.g. "implement_sort"
    placeholder: str         # Full original string e.g. "<<EXPAND:implement_sort>>"
    expanded: Optional[str] = None
    verified: bool = False
    retries: int = 0


@dataclass
class Blueprint:
    """
    Structured plan produced by the Reasoning Node.
    Contains the skeleton text + all detected sentinel zones.
    """
    raw: str                                    # Full blueprint text as returned by LLM
    sentinel_open: str = "<<EXPAND:"
    sentinel_close: str = ">>"
    zones: list[SentinelZone] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._parse_sentinels()

    def _parse_sentinels(self) -> None:
        pattern = re.escape(self.sentinel_open) + r"(.*?)" + re.escape(self.sentinel_close)
        self.zones = []
        for i, m in enumerate(re.finditer(pattern, self.raw, re.DOTALL)):
            self.zones.append(SentinelZone(
                index=i,
                tag=m.group(1).strip(),
                placeholder=m.group(0),
            ))

    @staticmethod
    def _strip_leading_heading(expansion: str, tag: str) -> str:
        """
        Remove heading lines at the start of an expansion that duplicate the
        blueprint heading immediately above the sentinel.
        e.g. if the expansion starts with "## Overview" or "# Overview", drop it.
        """
        lines = expansion.splitlines()
        while lines and re.match(r"^#{1,6}\s+", lines[0]):
            lines = lines[1:]
        # Also drop blank lines at the top after stripping
        while lines and not lines[0].strip():
            lines = lines[1:]
        return "\n".join(lines)

    def compose(self) -> str:
        """Replace all sentinels with their expansions to build the final output."""
        result = self.raw
        for zone in self.zones:
            if zone.expanded is not None:
                cleaned = self._strip_leading_heading(zone.expanded, zone.tag)
                replacement = cleaned
            else:
                replacement = zone.placeholder
            result = result.replace(zone.placeholder, replacement, 1)
        return result

    @property
    def all_expanded(self) -> bool:
        return all(z.expanded is not None for z in self.zones)

    @property
    def has_sentinels(self) -> bool:
        return len(self.zones) > 0


# ---------------------------------------------------------------------------
# Generation Result
# ---------------------------------------------------------------------------

class OutputStatus(str, Enum):
    SUCCESS = "success"
    PARTIAL = "partial"          # Some sentinels could not be verified
    FALLBACK_USED = "fallback"   # Cloud fallback was triggered
    LOCAL_ONLY = "local_only"    # Fast path, no blueprint


@dataclass
class GenerationResult:
    content: str
    status: OutputStatus
    path_taken: ExecutionPath
    complexity_score: float
    blueprint: Optional[Blueprint] = None
    retries_used: int = 0
    latency_ms: float = 0.0
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    model_reasoning: str = ""     # which reasoning model was called
    model_generation: str = ""    # which generation model was called
    cloud_tokens_approx: int = 0  # approx tokens sent to cloud (blueprint only for slow path)

    def to_openai_response(
        self,
        model_name: str = "bridge-hybrid",
        stream: bool = False,
    ) -> dict[str, Any]:
        """Serialize to OpenAI chat completion response format."""
        return {
            "id": f"chatcmpl-{self.request_id}",
            "object": "chat.completion",
            "created": int(self.created_at),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": self.content,
                    },
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": {
                # Accurate token counts require tiktoken; use -1 as placeholder
                "prompt_tokens": -1,
                "completion_tokens": -1,
                "total_tokens": -1,
            },
            # Bridge-specific extensions (ignored by standard OpenAI clients)
            "bridge_metadata": {
                "path": self.path_taken.value,
                "complexity_score": self.complexity_score,
                "status": self.status.value,
                "retries": self.retries_used,
                "latency_ms": self.latency_ms,
                "model_reasoning": self.model_reasoning,
                "model_generation": self.model_generation,
                "cloud_tokens_approx": self.cloud_tokens_approx,
            },
        }
