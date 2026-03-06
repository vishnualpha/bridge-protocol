"""
Reasoning Node Client

Wraps any OpenAI-compatible API (GPT-4o, Claude via proxy, Gemini, etc.)
and produces structured Blueprints with sentinel signals.
"""

from __future__ import annotations

import logging
import re
from typing import AsyncIterator, Optional

from openai import AsyncOpenAI

from .config import ReasoningNodeConfig, OrchestratorConfig
from .protocol import Blueprint

log = logging.getLogger(__name__)


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (Qwen3, DeepSeek-R1). Also strips unclosed blocks."""
    # Remove complete <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Remove unclosed <think> blocks (model cut off mid-thought)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()

# ---------------------------------------------------------------------------
# System prompt injected for blueprint generation
# ---------------------------------------------------------------------------

BLUEPRINT_SYSTEM_PROMPT = """\
You are the Reasoning Node of a Distributed Hybrid Inference system.

Your job is to produce a STRUCTURED BLUEPRINT — a high-level logical skeleton \
of the response — rather than the complete final answer.

Rules:
1. Write the skeleton: headings, outlines, logic structures, code stubs, \
   argument flow, etc.
2. For every section that requires DETAILED generation (implementation, \
   explanation, prose, body paragraphs, etc.), insert a sentinel signal in \
   the exact format:
       <<EXPAND: <short_descriptive_tag>>>
3. The sentinel tag must be lowercase_snake_case and describe what should be \
   generated there. Examples:
       <<EXPAND: implement_quicksort>>
       <<EXPAND: explain_gradient_descent>>
       <<EXPAND: write_conclusion_paragraph>>
4. Keep the skeleton concise. Do NOT expand the sentinels yourself.
5. You MAY include brief inline hints after sentinels in parentheses for the \
   Generation Node: <<EXPAND: implement_quicksort>> (in-place, Python 3)
6. For simple factual queries (greetings, single-word answers, math results), \
   return the final answer directly with NO sentinels.
7. CRITICAL — Blueprint cleanliness:
   - Each section heading must appear EXACTLY ONCE. Never repeat a heading.
   - Place the sentinel on its own line immediately after the heading.
   - Do NOT write both a sentinel AND prose for the same section — use one or the other.
   - Example of correct structure:
       ## Introduction
       <<EXPAND: write_introduction>>

       ## Implementation
       <<EXPAND: implement_main_logic>> (handle edge cases)

       ## Conclusion
       <<EXPAND: write_conclusion>>
"""


class ReasoningNode:
    def __init__(
        self,
        config: ReasoningNodeConfig,
        orchestrator_config: OrchestratorConfig,
    ) -> None:
        self.config = config
        self.orch_config = orchestrator_config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    async def generate_blueprint(
        self,
        messages: list[dict],
        system_override: Optional[str] = None,
    ) -> Blueprint:
        """
        Call the Reasoning Node to produce a blueprint for the given messages.
        Returns a Blueprint object with parsed sentinel zones.
        """
        system_prompt = system_override or BLUEPRINT_SYSTEM_PROMPT

        # Prepend blueprint system prompt without destroying user's system message
        augmented = [{"role": "system", "content": system_prompt}]
        for m in messages:
            if m["role"] != "system":
                augmented.append(m)
            else:
                # Merge user system message as a user turn to preserve intent
                augmented.append({
                    "role": "user",
                    "content": f"[Context from caller]: {m['content']}",
                })

        log.debug("Reasoning Node request: model=%s messages=%d",
                  self.config.model, len(augmented))

        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=augmented,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        raw_blueprint = _strip_think(response.choices[0].message.content or "")
        log.debug("Blueprint raw length=%d", len(raw_blueprint))

        return Blueprint(
            raw=raw_blueprint,
            sentinel_open=self.orch_config.sentinel_open,
            sentinel_close=self.orch_config.sentinel_close,
        )

    async def regenerate_zone(
        self,
        tag: str,
        context: str,
        original_messages: list[dict],
    ) -> str:
        """
        Fallback: ask the Reasoning Node to directly expand a single sentinel zone.
        Used when local retries are exhausted.
        """
        fallback_messages = [
            {
                "role": "system",
                "content": (
                    "You are a high-quality generation assistant. "
                    "Generate ONLY the content for the requested section. "
                    "No meta-commentary, no preamble."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Generate the content for section: [{tag}]\n\n"
                    f"Full context so far:\n{context}\n\n"
                    f"Original request:\n{original_messages[-1]['content']}"
                ),
            },
        ]

        log.info("Reasoning Node fallback for zone: %s", tag)
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=fallback_messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return _strip_think(response.choices[0].message.content or "")

    async def direct_complete(self, messages: list[dict]) -> str:
        """
        Direct cloud completion (cloud-only path or final fallback).
        No blueprint — just a standard chat completion.
        """
        log.info("Reasoning Node direct completion (cloud-only path)")
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return _strip_think(response.choices[0].message.content or "")
