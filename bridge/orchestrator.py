"""
Orchestrator

Central controller that:
  1. Assesses query complexity → RoutingDecision
  2. Executes Fast Path (local only) or Slow Path (blueprint → expand)
  3. Runs the Judge/Retry/Fallback agentic loop
  4. Returns a GenerationResult
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

from .config import BridgeConfig
from .generation_node import GenerationNode
from .judge import Judge
from .protocol import (
    Blueprint,
    ExecutionPath,
    GenerationResult,
    OutputStatus,
    RoutingDecision,
    SentinelZone,
)
from .reasoning_node import ReasoningNode

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Complexity heuristics (lightweight, no model call)
# ---------------------------------------------------------------------------

# Patterns that strongly suggest high complexity
_COMPLEX_PATTERNS = [
    r"\bimplement\b", r"\bbuild\b", r"\bdesign\b", r"\barchitect\b",
    r"\bexplain\b.{0,30}\b(in detail|thoroughly|step.by.step)\b",
    r"\bwrite\b.{0,40}\b(algorithm|system|module|class|function|program)\b",
    r"\bcompare\b.{0,40}\band\b",
    r"\banalyze\b", r"\bdebug\b", r"\boptimize\b",
    r"\bprove\b", r"\bderive\b", r"\bcalculate\b.{0,40}\bstep\b",
    r"\bplan\b.{0,40}\b(project|roadmap|strategy)\b",
    r"\bsummarize\b.{0,60}\b(document|paper|article)\b",
    r"\bmulti.step\b", r"\blong.form\b",
]

# Patterns that suggest low complexity (fast path)
_SIMPLE_PATTERNS = [
    r"^(hi|hello|hey|thanks|thank you|ok|okay|yes|no|sure|bye)\b",
    r"^what (is|are) (the )?\w{1,20}\?*$",
    r"^(list|name) \d+ ",
    r"^translate\b.{0,30}to\b",
    r"^(fix|correct) (the )?(typo|spelling|grammar)\b",
    r"^(what time|what date|how old)\b",
]

_COMPLEXITY_WEIGHTS = {
    "length_long": (0.25, lambda q: len(q.split()) > 60),
    "length_medium": (0.10, lambda q: 30 < len(q.split()) <= 60),
    "multi_sentence": (0.10, lambda q: q.count(".") + q.count("?") + q.count("!") > 2),
    "has_code_request": (0.20, lambda q: bool(re.search(r"\bcode\b|\bfunction\b|\bclass\b|\bscript\b|\btree\b|\balgorithm\b", q, re.I))),
    "complex_pattern": (0.30, lambda q: any(re.search(p, q, re.I) for p in _COMPLEX_PATTERNS)),
    "multi_op": (0.15, lambda q: bool(re.search(r"\b(insert|delete|search|update|create)\b.{0,60}\b(insert|delete|search|update|create)\b", q, re.I))),
    "simple_pattern": (-0.50, lambda q: bool(re.search("|".join(_SIMPLE_PATTERNS), q.strip(), re.I))),
}


def _assess_complexity(query: str) -> tuple[float, str]:
    """Return (score 0-1, reasoning string)."""
    score = 0.0
    reasons = []
    for name, (weight, check) in _COMPLEXITY_WEIGHTS.items():
        if check(query):
            score += weight
            reasons.append(f"{name}({weight:+.2f})")
    score = max(0.0, min(1.0, score))
    return score, ", ".join(reasons) if reasons else "baseline"


# ---------------------------------------------------------------------------
# Sliding window context management
# ---------------------------------------------------------------------------

def _trim_to_window(messages: list[dict], max_tokens: int) -> list[dict]:
    """
    Naively trim messages from the oldest (preserving system prompt) to fit
    within the sliding window token budget. Uses word count as a proxy.
    """
    # Always keep system message
    system = [m for m in messages if m["role"] == "system"]
    non_system = [m for m in messages if m["role"] != "system"]

    budget = max_tokens
    kept = []
    for m in reversed(non_system):
        word_count = len(m.get("content", "").split())
        if word_count <= budget:
            kept.insert(0, m)
            budget -= word_count
        else:
            break  # drop older messages

    return system + kept


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.orch = config.orchestrator
        self.reasoning_node = ReasoningNode(config.reasoning, config.orchestrator)
        self.generation_node = GenerationNode(config.generation, config.orchestrator)
        self.judge = Judge(config)

    async def run(self, messages: list[dict]) -> GenerationResult:
        """Main entry point. Given a list of OpenAI-format messages, return a result."""
        start = time.monotonic()

        # Apply sliding window context management
        if self.orch.enable_sliding_window:
            messages = _trim_to_window(messages, self.orch.sliding_window_tokens)

        # Extract user query for complexity assessment
        user_query = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )

        # ----------------------------------------------------------------
        # Step 1: Complexity Assessment → Routing Decision
        # ----------------------------------------------------------------
        score, reasoning = _assess_complexity(user_query)
        log.info("Complexity score=%.2f path_hint=%s reasoning=%s",
                 score, "slow" if score >= self.orch.complexity_threshold else "fast", reasoning)

        if score >= self.orch.complexity_threshold and not self.orch.always_try_local_first:
            routing = RoutingDecision(
                path=ExecutionPath.SLOW,
                complexity_score=score,
                reasoning=reasoning,
            )
        else:
            routing = RoutingDecision(
                path=ExecutionPath.FAST,
                complexity_score=score,
                reasoning=reasoning,
            )

        # ----------------------------------------------------------------
        # Step 2: Execute chosen path
        # ----------------------------------------------------------------
        if routing.path == ExecutionPath.FAST or self.orch.always_try_local_first:
            result = await self._fast_path(messages, user_query, routing, start)
            if result is not None:
                return result
            # Fast path failed → escalate to slow path
            log.info("Fast path failed or low quality, escalating to slow path")
            routing = RoutingDecision(
                path=ExecutionPath.SLOW,
                complexity_score=score,
                reasoning=reasoning + " [escalated]",
            )

        return await self._slow_path(messages, user_query, routing, start)

    # -----------------------------------------------------------------------
    # Fast Path: local-only generation
    # -----------------------------------------------------------------------

    async def _fast_path(
        self,
        messages: list[dict],
        user_query: str,
        routing: RoutingDecision,
        start: float,
    ) -> Optional[GenerationResult]:
        try:
            content = await self.generation_node.direct_complete(messages)
        except Exception as exc:
            log.warning("Fast path generation failed: %s", exc)
            return None

        # Verify fast-path output
        if self.orch.enable_judge:
            verdict = await self.judge.verify(
                tag="direct_response",
                content=content,
                blueprint_raw="",
                original_query=user_query,
            )
            if not verdict.passed:
                log.info("Fast path judge failed: %s", verdict.error)
                return None  # Trigger escalation

        latency = (time.monotonic() - start) * 1000
        return GenerationResult(
            content=content,
            status=OutputStatus.LOCAL_ONLY,
            path_taken=ExecutionPath.FAST,
            complexity_score=routing.complexity_score,
            retries_used=0,
            latency_ms=latency,
            model_generation=self.config.generation.model,
            cloud_tokens_approx=0,  # nothing sent to cloud on fast path
        )

    # -----------------------------------------------------------------------
    # Slow Path: blueprint → sentinel expansion
    # -----------------------------------------------------------------------

    async def _slow_path(
        self,
        messages: list[dict],
        user_query: str,
        routing: RoutingDecision,
        start: float,
    ) -> GenerationResult:
        # Step A: Get blueprint from Reasoning Node
        try:
            blueprint = await self.reasoning_node.generate_blueprint(messages)
        except Exception as exc:
            log.error("Reasoning Node failed: %s — falling back to cloud direct", exc)
            content = await self.reasoning_node.direct_complete(messages)
            latency = (time.monotonic() - start) * 1000
            return GenerationResult(
                content=content,
                status=OutputStatus.FALLBACK_USED,
                path_taken=ExecutionPath.CLOUD_ONLY,
                complexity_score=routing.complexity_score,
                latency_ms=latency,
                model_reasoning=self.config.reasoning.model,
            )

        # If the blueprint has no sentinels, the Reasoning Node already gave
        # a complete answer — return it directly.
        if not blueprint.has_sentinels:
            log.info("Blueprint has no sentinels — using blueprint text as final output")
            latency = (time.monotonic() - start) * 1000
            return GenerationResult(
                content=blueprint.raw,
                status=OutputStatus.SUCCESS,
                path_taken=ExecutionPath.SLOW,
                complexity_score=routing.complexity_score,
                blueprint=blueprint,
                latency_ms=latency,
                model_reasoning=self.config.reasoning.model,
            )

        # Step B: Expand each sentinel zone sequentially, passing prior
        # expansions as context so each zone can match style and avoid repetition.
        total_retries = 0
        any_fallback = False
        prior_expansions_parts: list[str] = []

        for zone in blueprint.zones:
            prior_ctx = "\n\n".join(prior_expansions_parts) if prior_expansions_parts else None
            expansion, retries, used_fallback = await self._expand_zone_with_retry(
                zone=zone,
                blueprint=blueprint,
                messages=messages,
                user_query=user_query,
                prior_expansions=prior_ctx,
            )
            zone.expanded = expansion
            prior_expansions_parts.append(f"[{zone.tag}]:\n{expansion}")
            total_retries += retries
            if used_fallback:
                any_fallback = True

        latency = (time.monotonic() - start) * 1000
        status = (
            OutputStatus.FALLBACK_USED if any_fallback else OutputStatus.SUCCESS
        )

        final_content = blueprint.compose()
        # Approx tokens: blueprint sent to cloud vs full output (word count proxy)
        blueprint_tokens = len(blueprint.raw.split())
        full_tokens = len(final_content.split())

        return GenerationResult(
            content=final_content,
            status=status,
            path_taken=ExecutionPath.SLOW,
            complexity_score=routing.complexity_score,
            blueprint=blueprint,
            retries_used=total_retries,
            latency_ms=latency,
            model_reasoning=self.config.reasoning.model,
            model_generation=self.config.generation.model,
            cloud_tokens_approx=blueprint_tokens,
        )

    # -----------------------------------------------------------------------
    # Agentic Verification Loop for a single sentinel zone
    # -----------------------------------------------------------------------

    async def _expand_zone_with_retry(
        self,
        zone: SentinelZone,
        blueprint: Blueprint,
        messages: list[dict],
        user_query: str,
        prior_expansions: Optional[str] = None,
    ) -> tuple[str, int, bool]:
        """
        Returns (final_content, total_retries, used_cloud_fallback).
        """
        max_retries = self.orch.max_local_retries
        error_context = ""

        for attempt in range(max_retries + 1):
            zone.retries = attempt

            # Generate
            if attempt == 0:
                content = await self.generation_node.expand_zone(
                    zone=zone,
                    blueprint=blueprint,
                    original_messages=messages,
                    prior_expansions=prior_expansions,
                )
            else:
                content = await self.generation_node.retry_expand_zone(
                    zone=zone,
                    blueprint=blueprint,
                    original_messages=messages,
                    error_context=error_context,
                )

            # Verify
            verdict = await self.judge.verify(
                tag=zone.tag,
                content=content,
                blueprint_raw=blueprint.raw,
                original_query=user_query,
            )

            if verdict.passed:
                zone.verified = True
                return content, attempt, False

            error_context = verdict.error
            log.warning("Zone [%s] failed verification (attempt %d/%d): %s",
                        zone.tag, attempt + 1, max_retries + 1, verdict.error)

        # All retries exhausted → cloud fallback
        log.info("Zone [%s] exhausted local retries — cloud fallback", zone.tag)
        try:
            fallback_content = await self.reasoning_node.regenerate_zone(
                tag=zone.tag,
                context=blueprint.raw,
                original_messages=messages,
            )
            zone.verified = True
            return fallback_content, max_retries, True
        except Exception as exc:
            log.error("Cloud fallback also failed for zone [%s]: %s", zone.tag, exc)
            return f"[Generation failed for section: {zone.tag}]", max_retries, True
