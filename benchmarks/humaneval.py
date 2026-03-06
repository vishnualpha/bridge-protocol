"""
HumanEval Benchmark  (Chen et al. 2021)
https://github.com/openai/human-eval

Tests code generation quality.
Downloads the dataset from HuggingFace datasets.

Metric: pass@1 (functional correctness via exec)
"""

from __future__ import annotations

import ast
import re
import textwrap
import traceback
from typing import Any

from .base import BaseBenchmark, BenchmarkSample

HUMANEVAL_PROMPT_TEMPLATE = """\
Complete the following Python function. Return ONLY the complete function body \
(including the def line). Do not include any explanation.

{prompt}
"""


class HumanEvalBenchmark(BaseBenchmark):
    name = "humaneval"

    def load_samples(self) -> list[BenchmarkSample]:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("pip install datasets")

        ds = load_dataset("openai_humaneval", split="test")
        samples = []
        for item in ds:
            samples.append(
                BenchmarkSample(
                    sample_id=item["task_id"],
                    prompt=HUMANEVAL_PROMPT_TEMPLATE.format(prompt=item["prompt"]),
                    expected={
                        "entry_point": item["entry_point"],
                        "test": item["test"],
                        "canonical_solution": item["canonical_solution"],
                    },
                    metadata={"prompt_raw": item["prompt"]},
                )
            )
        return samples

    def extract_answer(self, raw: str) -> str:
        """Extract clean Python code from model output."""
        # Remove markdown fences
        code = re.sub(r"```(?:python)?\n?", "", raw)
        code = re.sub(r"```", "", code)
        return code.strip()

    def is_correct(self, predicted: str, expected: Any) -> bool:
        """Execute the generated code + test cases and check for pass."""
        entry_point: str = expected["entry_point"]
        test_code: str = expected["test"]

        # Combine generated code + test harness
        full_code = predicted + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"

        try:
            exec_globals: dict = {}
            exec(compile(full_code, "<string>", "exec"), exec_globals)
            return True
        except Exception:
            return False

    def build_messages(self, sample: BenchmarkSample) -> list[dict]:
        return [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. "
                    "Complete the function exactly as specified. "
                    "Return only valid Python code."
                ),
            },
            {"role": "user", "content": sample.prompt},
        ]
