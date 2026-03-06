"""
HellaSwag Benchmark  (Zellers et al. 2019)
https://huggingface.co/datasets/Rowan/hellaswag

Tests commonsense NLI / sentence completion.
Metric: accuracy (multiple choice, 4 options).
"""

from __future__ import annotations

import re
from typing import Any

from .base import BaseBenchmark, BenchmarkSample

HELLASWAG_PROMPT_TEMPLATE = """\
Choose the most plausible continuation for the following scenario. \
Reply with ONLY the number (1, 2, 3, or 4).

Scenario: {ctx}

1) {e0}
2) {e1}
3) {e2}
4) {e3}
"""


class HellaSwagBenchmark(BaseBenchmark):
    name = "hellaswag"

    def load_samples(self) -> list[BenchmarkSample]:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("pip install datasets")

        ds = load_dataset("Rowan/hellaswag", split="validation")
        samples = []
        for i, item in enumerate(ds):
            endings = item["endings"]
            # Pad to 4 endings if necessary
            while len(endings) < 4:
                endings.append("")

            samples.append(
                BenchmarkSample(
                    sample_id=f"hellaswag_{i}",
                    prompt=HELLASWAG_PROMPT_TEMPLATE.format(
                        ctx=item["ctx"],
                        e0=endings[0],
                        e1=endings[1],
                        e2=endings[2],
                        e3=endings[3],
                    ),
                    # label is a string "0"–"3", convert to 1-indexed for prompt
                    expected=str(int(item["label"]) + 1),
                    metadata={"activity_label": item.get("activity_label", "")},
                )
            )
        return samples

    def extract_answer(self, raw: str) -> str:
        raw = raw.strip()
        match = re.search(r"\b([1-4])\b", raw)
        if match:
            return match.group(1)
        return raw[:1] if raw else ""

    def is_correct(self, predicted: str, expected: Any) -> bool:
        return predicted.strip() == str(expected).strip()
