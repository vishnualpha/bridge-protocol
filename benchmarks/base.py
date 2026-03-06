"""
Base class and shared utilities for all benchmark runners.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

from openai import AsyncOpenAI

log = logging.getLogger(__name__)


@dataclass
class BenchmarkSample:
    sample_id: str
    prompt: str
    expected: Any                    # Ground truth (answer string, label, etc.)
    metadata: dict = field(default_factory=dict)


@dataclass
class SampleResult:
    sample_id: str
    predicted: str
    correct: bool
    latency_ms: float
    path_taken: str = ""             # "fast" | "slow" | "cloud" — from bridge_metadata
    complexity_score: float = 0.0
    retries: int = 0
    cloud_tokens: int = 0            # tokens sent to cloud (0 on fast path)
    output_tokens: int = 0           # approx total output tokens
    error: str = ""


@dataclass
class BenchmarkReport:
    benchmark: str
    model: str
    total: int
    correct: int
    accuracy: float
    avg_latency_ms: float
    fast_path_pct: float
    slow_path_pct: float
    avg_retries: float
    avg_cloud_tokens: float = 0.0
    avg_output_tokens: float = 0.0
    bandwidth_savings_pct: float = 0.0   # (1 - cloud_tokens/output_tokens) for slow path
    results: list[SampleResult] = field(default_factory=list)

    def print_summary(self) -> None:
        print(f"\n{'='*60}")
        print(f"  {self.benchmark.upper()} Results")
        print(f"{'='*60}")
        print(f"  Model          : {self.model}")
        print(f"  Accuracy       : {self.correct}/{self.total} = {self.accuracy:.1%}")
        print(f"  Avg Latency    : {self.avg_latency_ms:.0f} ms")
        print(f"  Fast path      : {self.fast_path_pct:.1%}")
        print(f"  Slow path      : {self.slow_path_pct:.1%}")
        print(f"  Avg Retries    : {self.avg_retries:.2f}")
        print(f"  Cloud tokens   : {self.avg_cloud_tokens:.0f} avg (vs {self.avg_output_tokens:.0f} output)")
        if self.bandwidth_savings_pct > 0:
            print(f"  Bandwidth save : {self.bandwidth_savings_pct:.1%} fewer tokens to cloud")
        print(f"{'='*60}\n")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["results"] = [asdict(r) for r in self.results]
        return d


class BaseBenchmark(ABC):
    """
    Abstract benchmark runner.

    Subclasses implement:
      - load_samples() → list[BenchmarkSample]
      - extract_answer(raw: str) → str
      - is_correct(predicted: str, expected: Any) → bool
    """

    name: str = "base"

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str = "bridge-hybrid",
        max_samples: Optional[int] = None,
        concurrency: int = 4,
        output_dir: str = "results",
    ) -> None:
        self.client = client
        self.model = model
        self.max_samples = max_samples
        self.concurrency = concurrency
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def load_samples(self) -> list[BenchmarkSample]:
        """Load and return benchmark samples."""
        ...

    @abstractmethod
    def extract_answer(self, raw: str) -> str:
        """Extract the canonical answer from raw model output."""
        ...

    @abstractmethod
    def is_correct(self, predicted: str, expected: Any) -> bool:
        """Compare predicted vs expected."""
        ...

    def build_messages(self, sample: BenchmarkSample) -> list[dict]:
        """Build the chat messages list for a sample. Override to customise."""
        return [{"role": "user", "content": sample.prompt}]

    async def _run_single(
        self, sample: BenchmarkSample, sem: asyncio.Semaphore
    ) -> SampleResult:
        async with sem:
            start = time.monotonic()
            error = ""
            raw = ""
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=self.build_messages(sample),
                    temperature=0.0,
                )
                raw = response.choices[0].message.content or ""

                # Extract bridge metadata if present (non-standard field)
                bridge_meta: dict = {}
                if hasattr(response, "model_extra") and response.model_extra:
                    bridge_meta = response.model_extra.get("bridge_metadata", {})
                # Also handle raw dict form
                if not bridge_meta and hasattr(response, "__dict__"):
                    bridge_meta = getattr(response, "bridge_metadata", {}) or {}

            except Exception as exc:
                error = str(exc)
                log.warning("Sample %s failed: %s", sample.sample_id, exc)

            latency = (time.monotonic() - start) * 1000
            predicted = self.extract_answer(raw) if raw else ""
            correct = self.is_correct(predicted, sample.expected) if not error else False

            output_tokens = len(raw.split()) if raw else 0
            cloud_tokens = bridge_meta.get("cloud_tokens_approx", output_tokens)  # baseline: full output goes to cloud

            return SampleResult(
                sample_id=sample.sample_id,
                predicted=predicted,
                correct=correct,
                latency_ms=latency,
                path_taken=bridge_meta.get("path", "unknown"),
                complexity_score=bridge_meta.get("complexity_score", 0.0),
                retries=bridge_meta.get("retries", 0),
                cloud_tokens=cloud_tokens,
                output_tokens=output_tokens,
                error=error,
            )

    async def run(self) -> BenchmarkReport:
        samples = self.load_samples()
        if self.max_samples:
            samples = samples[: self.max_samples]

        log.info("Running %s: %d samples (concurrency=%d)", self.name, len(samples), self.concurrency)

        sem = asyncio.Semaphore(self.concurrency)
        tasks = [self._run_single(s, sem) for s in samples]
        results: list[SampleResult] = await asyncio.gather(*tasks)

        # Compute metrics
        total = len(results)
        correct = sum(1 for r in results if r.correct)
        avg_latency = sum(r.latency_ms for r in results) / total if total else 0
        fast = sum(1 for r in results if r.path_taken == "fast")
        slow = sum(1 for r in results if r.path_taken == "slow")
        avg_retries = sum(r.retries for r in results) / total if total else 0
        avg_cloud = sum(r.cloud_tokens for r in results) / total if total else 0
        avg_output = sum(r.output_tokens for r in results) / total if total else 0
        # Bandwidth savings: how much less we sent to the cloud vs a cloud-only system
        bw_savings = 1.0 - (avg_cloud / avg_output) if avg_output > 0 else 0.0

        report = BenchmarkReport(
            benchmark=self.name,
            model=self.model,
            total=total,
            correct=correct,
            accuracy=correct / total if total else 0,
            avg_latency_ms=avg_latency,
            fast_path_pct=fast / total if total else 0,
            slow_path_pct=slow / total if total else 0,
            avg_retries=avg_retries,
            avg_cloud_tokens=avg_cloud,
            avg_output_tokens=avg_output,
            bandwidth_savings_pct=bw_savings,
            results=results,
        )

        # Save results
        out_path = self.output_dir / f"{self.name}_results.json"
        out_path.write_text(json.dumps(report.to_dict(), indent=2))
        log.info("Results saved to %s", out_path)

        return report
