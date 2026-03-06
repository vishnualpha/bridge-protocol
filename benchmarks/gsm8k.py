"""
GSM8K Benchmark  (Cobbe et al. 2021)
https://huggingface.co/datasets/gsm8k

Tests grade-school math reasoning.
Metric: accuracy on final numerical answer.
"""

from __future__ import annotations

import re
from typing import Any

from .base import BaseBenchmark, BenchmarkSample

GSM8K_PROMPT_TEMPLATE = """\
Solve the following math problem step by step. At the end, write your final \
answer on a new line in the format: "#### <number>"

Problem: {question}
"""


class GSM8KBenchmark(BaseBenchmark):
    name = "gsm8k"

    def load_samples(self) -> list[BenchmarkSample]:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("pip install datasets")

        ds = load_dataset("gsm8k", "main", split="test")
        samples = []
        for i, item in enumerate(ds):
            # Ground truth is after "####" in the answer field
            answer_raw = item["answer"]
            gt_match = re.search(r"####\s*([\d,\.\-]+)", answer_raw)
            gt = gt_match.group(1).replace(",", "").strip() if gt_match else ""

            samples.append(
                BenchmarkSample(
                    sample_id=f"gsm8k_{i}",
                    prompt=GSM8K_PROMPT_TEMPLATE.format(question=item["question"]),
                    expected=gt,
                    metadata={"answer_raw": answer_raw},
                )
            )
        return samples

    def extract_answer(self, raw: str) -> str:
        """Extract the number after ####."""
        match = re.search(r"####\s*([\d,\.\-]+)", raw)
        if match:
            return match.group(1).replace(",", "").strip()
        # Fallback: last standalone number
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", raw)
        if numbers:
            return numbers[-1].replace(",", "")
        return raw.strip()

    def is_correct(self, predicted: str, expected: Any) -> bool:
        try:
            return abs(float(predicted) - float(str(expected))) < 1e-6
        except (ValueError, TypeError):
            return predicted.strip() == str(expected).strip()
