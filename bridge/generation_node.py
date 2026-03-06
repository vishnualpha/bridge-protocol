"""
Generation Node Client

Wraps any OpenAI-compatible local inference server (Ollama, LM Studio,
llama.cpp server, vLLM, etc.) and expands sentinel zones from a Blueprint.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from openai import AsyncOpenAI

from .config import GenerationNodeConfig, OrchestratorConfig
from .protocol import Blueprint, SentinelZone

log = logging.getLogger(__name__)


def _strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (Qwen3, DeepSeek-R1). Also strips unclosed blocks."""
    # Remove complete <think>...</think> blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Remove unclosed <think> blocks (model cut off mid-thought)
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL)
    return text.strip()


# ---------------------------------------------------------------------------
# System prompt for sentinel expansion
# ---------------------------------------------------------------------------

EXPANSION_SYSTEM_PROMPT = """\
You are the Generation Node of a Distributed Hybrid Inference system.

You will receive:
  1. A BLUEPRINT — a structured skeleton created by the Reasoning Node.
  2. A specific SECTION TAG that you must expand.
  3. (Optionally) content already written for previous sections.

Rules:
1. Generate ONLY the content for the specified section.
2. Do NOT repeat headings, section titles, or any text already present in \
   the blueprint or prior sections — your output slots in directly beneath \
   the heading, replacing the sentinel marker.
3. Match the tone, style, and terminology established by the blueprint and \
   prior sections so the final document reads cohesively.
4. Do NOT include the sentinel marker (<<EXPAND: ...>>) anywhere in your output.
5. Do NOT add meta-commentary like "Here is the section:" — output the \
   content directly.
6. Output plain prose, code, or structured text as appropriate.
"""


class GenerationNode:
    def __init__(
        self,
        config: GenerationNodeConfig,
        orchestrator_config: OrchestratorConfig,
    ) -> None:
        self.config = config
        self.orch_config = orchestrator_config
        self._client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    async def expand_zone(
        self,
        zone: SentinelZone,
        blueprint: Blueprint,
        original_messages: list[dict],
        extra_context: Optional[str] = None,
        prior_expansions: Optional[str] = None,
    ) -> str:
        """
        Expand a single sentinel zone using the local model.
        Returns the generated content for that zone.
        prior_expansions: text of already-expanded sections for coherence context.
        """
        user_query = original_messages[-1]["content"] if original_messages else ""
        context_hint = extra_context or ""

        prior_block = (
            f"\nPREVIOUS SECTIONS (already written — do NOT repeat):\n{prior_expansions}\n"
            if prior_expansions else ""
        )

        messages = [
            {"role": "system", "content": EXPANSION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"ORIGINAL REQUEST:\n{user_query}\n\n"
                    f"BLUEPRINT SKELETON:\n{blueprint.raw}\n"
                    + prior_block
                    + f"\nYOUR TASK: Write the content for section [{zone.tag}] only.\n"
                    + (f"\nADDITIONAL CONTEXT:\n{context_hint}" if context_hint else "")
                ),
            },
        ]

        log.debug("Generation Node expanding zone: %s (attempt %d)",
                  zone.tag, zone.retries + 1)

        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return _strip_think(response.choices[0].message.content or "")

    async def direct_complete(
        self,
        messages: list[dict],
    ) -> str:
        """
        Fast-path: direct local completion without a blueprint.
        Used for low-complexity queries.
        """
        log.debug("Generation Node fast-path completion")
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return _strip_think(response.choices[0].message.content or "")

    async def retry_expand_zone(
        self,
        zone: SentinelZone,
        blueprint: Blueprint,
        original_messages: list[dict],
        error_context: str,
    ) -> str:
        """
        Re-expand a zone with error feedback from the Judge.
        """
        user_query = original_messages[-1]["content"] if original_messages else ""

        messages = [
            {"role": "system", "content": EXPANSION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"ORIGINAL REQUEST:\n{user_query}\n\n"
                    f"BLUEPRINT SKELETON:\n{blueprint.raw}\n\n"
                    f"YOUR TASK: Re-expand section [{zone.tag}] (retry {zone.retries})\n\n"
                    f"PREVIOUS ATTEMPT FAILED WITH:\n{error_context}\n\n"
                    "Fix the issues and generate a corrected version."
                ),
            },
        ]

        log.info("Generation Node retry for zone: %s (retry=%d)", zone.tag, zone.retries)
        response = await self._client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=min(self.config.temperature + 0.1 * zone.retries, 1.0),
            max_tokens=self.config.max_tokens,
        )
        return _strip_think(response.choices[0].message.content or "")
