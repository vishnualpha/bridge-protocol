"""
MMLU Benchmark  (Hendrycks et al. 2020)
https://huggingface.co/datasets/cais/mmlu

Tests multi-domain academic knowledge (57 subjects).
Metric: accuracy (multiple choice A/B/C/D)
"""

from __future__ import annotations

import re
from typing import Any, Optional

from .base import BaseBenchmark, BenchmarkSample

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology", "high_school_statistics",
    "high_school_us_history", "high_school_world_history", "human_aging",
    "human_sexuality", "international_law", "jurisprudence",
    "logical_fallacies", "machine_learning", "management", "marketing",
    "medical_genetics", "miscellaneous", "moral_disputes", "moral_scenarios",
    "nutrition", "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology", "us_foreign_policy",
    "virology", "world_religions",
]

CHOICES = ["A", "B", "C", "D"]

MMLU_PROMPT_TEMPLATE = """\
The following is a multiple choice question. Choose the single best answer \
(A, B, C, or D). Reply with ONLY the letter.

Question: {question}

A) {A}
B) {B}
C) {C}
D) {D}
"""


class MMLUBenchmark(BaseBenchmark):
    name = "mmlu"

    def __init__(
        self,
        *args,
        subjects: Optional[list[str]] = None,
        split: str = "test",
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.subjects = subjects or MMLU_SUBJECTS
        self.split = split

    def load_samples(self) -> list[BenchmarkSample]:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("pip install datasets")

        samples = []
        for subject in self.subjects:
            ds = load_dataset("cais/mmlu", subject, split=self.split)
            for i, item in enumerate(ds):
                choices = item["choices"]
                samples.append(
                    BenchmarkSample(
                        sample_id=f"{subject}_{i}",
                        prompt=MMLU_PROMPT_TEMPLATE.format(
                            question=item["question"],
                            A=choices[0],
                            B=choices[1],
                            C=choices[2],
                            D=choices[3],
                        ),
                        expected=CHOICES[item["answer"]],
                        metadata={"subject": subject},
                    )
                )
        return samples

    def extract_answer(self, raw: str) -> str:
        raw = raw.strip().upper()
        # Look for a bare letter first
        match = re.search(r"\b([A-D])\b", raw)
        if match:
            return match.group(1)
        # Sometimes model outputs "The answer is B"
        match = re.search(r"answer is ([A-D])", raw, re.I)
        if match:
            return match.group(1).upper()
        return raw[:1] if raw else ""

    def is_correct(self, predicted: str, expected: Any) -> bool:
        return predicted.strip().upper() == str(expected).strip().upper()
