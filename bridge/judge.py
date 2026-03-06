"""
Judge / Verification Module

Evaluates expanded content against quality criteria.
Returns a VerificationResult with pass/fail and error details.

Verification strategies (applied in order, configurable):
  1. Non-empty check
  2. Sentinel leakage check (expansion still contains unexpanded sentinels)
  3. Code syntax check (if content looks like code)
  4. LLM self-critique (lightweight eval via local or cloud model)
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from typing import Optional

from openai import AsyncOpenAI

from .config import BridgeConfig, OrchestratorConfig

log = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    passed: bool
    error: str = ""
    strategy: str = ""      # Which check caught the failure


class Judge:
    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.orch = config.orchestrator

        # Choose backend for LLM-based checks
        if self.orch.judge_backend == "cloud":
            node_cfg = config.reasoning
        else:
            node_cfg = config.generation

        self._client = AsyncOpenAI(
            api_key=node_cfg.api_key,
            base_url=node_cfg.base_url,
            timeout=node_cfg.timeout,
        )
        self._judge_model = node_cfg.model

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    async def verify(
        self,
        tag: str,
        content: str,
        blueprint_raw: str,
        original_query: str,
    ) -> VerificationResult:
        """
        Run all verification checks on expanded content.
        Returns on first failure.
        """
        if not self.orch.enable_judge:
            return VerificationResult(passed=True, strategy="disabled")

        # 1. Non-empty
        result = self._check_non_empty(content)
        if not result.passed:
            return result

        # 2. No unreplaced sentinels leaked in
        result = self._check_no_sentinel_leakage(content)
        if not result.passed:
            return result

        # 3. Syntax check if code-like
        if self._looks_like_python(content):
            result = self._check_python_syntax(content)
            if not result.passed:
                return result

        # 4. LLM self-critique (lightweight)
        result = await self._check_llm_critique(tag, content, original_query)
        if not result.passed:
            return result

        return VerificationResult(passed=True, strategy="all_passed")

    # -----------------------------------------------------------------------
    # Individual checks
    # -----------------------------------------------------------------------

    def _check_non_empty(self, content: str) -> VerificationResult:
        stripped = content.strip()
        if not stripped or len(stripped) < 10:
            return VerificationResult(
                passed=False,
                error="Generated content is empty or too short.",
                strategy="non_empty",
            )
        return VerificationResult(passed=True, strategy="non_empty")

    def _check_no_sentinel_leakage(self, content: str) -> VerificationResult:
        open_marker = re.escape(self.orch.sentinel_open)
        close_marker = re.escape(self.orch.sentinel_close)
        pattern = open_marker + r".*?" + close_marker
        match = re.search(pattern, content, re.DOTALL)
        if match:
            return VerificationResult(
                passed=False,
                error=f"Unexpanded sentinel found in output: {match.group(0)}",
                strategy="sentinel_leakage",
            )
        return VerificationResult(passed=True, strategy="sentinel_leakage")

    def _check_python_syntax(self, content: str) -> VerificationResult:
        # Strip markdown code fences if present
        code = re.sub(r"```(?:python)?\n?", "", content).strip()
        try:
            ast.parse(code)
            return VerificationResult(passed=True, strategy="python_syntax")
        except SyntaxError as e:
            return VerificationResult(
                passed=False,
                error=f"Python syntax error: {e}",
                strategy="python_syntax",
            )

    async def _check_llm_critique(
        self,
        tag: str,
        content: str,
        original_query: str,
    ) -> VerificationResult:
        """
        Ask the judge model: does this content correctly fulfill the section tag?
        Uses a very short, structured prompt to minimise latency.
        """
        prompt = (
            f"Section to fill: [{tag}]\n"
            f"Original user request: {original_query[:300]}\n\n"
            f"Generated content (first 800 chars):\n{content[:800]}\n\n"
            "Does the generated content correctly and completely fulfill the section? "
            "Reply with exactly one word: YES or NO. "
            "If NO, add a colon and a brief reason on the same line."
        )
        try:
            response = await self._client.chat.completions.create(
                model=self._judge_model,
                messages=[
                    {"role": "system", "content": "You are a strict quality evaluator."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=60,
            )
            verdict = (response.choices[0].message.content or "").strip()
            log.debug("Judge verdict for [%s]: %s", tag, verdict)

            if verdict.upper().startswith("NO"):
                reason = verdict[3:].strip() if len(verdict) > 3 else "Quality check failed."
                return VerificationResult(
                    passed=False,
                    error=reason,
                    strategy="llm_critique",
                )
        except Exception as exc:
            # Judge failure is non-fatal — log and pass through
            log.warning("Judge LLM call failed (non-fatal): %s", exc)

        return VerificationResult(passed=True, strategy="llm_critique")

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _looks_like_python(self, content: str) -> bool:
        """Heuristic: does this look like it contains Python code?"""
        indicators = [
            r"```python",
            r"\bdef \w+\(",
            r"\bclass \w+[:(]",
            r"\bimport \w+",
            r"\bfor \w+ in ",
            r"\bif __name__",
        ]
        for pattern in indicators:
            if re.search(pattern, content):
                return True
        return False
