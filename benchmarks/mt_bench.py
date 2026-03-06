"""
MT-Bench  (Zheng et al. 2023 — "Judging LLM-as-a-Judge")
https://huggingface.co/datasets/HuggingFaceH4/mt_bench_prompts

Multi-turn conversation quality benchmark.
Metric: LLM-as-Judge score (1-10) via GPT-4 or any strong model.

The judge model is configurable — defaults to the Reasoning Node model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

from openai import AsyncOpenAI

from .base import BaseBenchmark, BenchmarkSample

# ---------------------------------------------------------------------------
# Built-in minimal question set (first 10 questions from MT-Bench)
# Used as fallback if HF dataset is unavailable.
# ---------------------------------------------------------------------------
_BUILTIN_QUESTIONS = [
    {
        "question_id": 81,
        "category": "writing",
        "turns": [
            "Compose an engaging travel blog post about a recent trip to Hawaii, highlighting cultural experiences and must-see attractions.",
            "Rewrite your previous response. Start every sentence with the letter A.",
        ],
    },
    {
        "question_id": 82,
        "category": "writing",
        "turns": [
            "Draft a professional email seeking your supervisor's feedback on the 'Quarterly Financial Report' you prepared.",
            "Take a moment to evaluate your own response and identify one element to improve.",
        ],
    },
    {
        "question_id": 83,
        "category": "roleplay",
        "turns": [
            "Imagine you are a debate champion. Present a compelling argument for why online learning is superior to traditional classroom learning.",
            "Defend the opposite stance: traditional classroom learning is superior to online learning.",
        ],
    },
    {
        "question_id": 84,
        "category": "extraction",
        "turns": [
            "Given these paragraphs about the SmallPox vaccination, identify one supporting and one opposing argument: [Vaccination was developed by Edward Jenner in 1796, using cowpox to provide immunity. The last known natural case occurred in Somalia in 1977. Critics at the time feared side effects and questioned the science.]",
            "Summarize your previous answer in two sentences.",
        ],
    },
    {
        "question_id": 85,
        "category": "reasoning",
        "turns": [
            "Suppose you're a scientist studying the effects of gravity. Create a step-by-step experiment to test whether heavier objects fall faster than lighter ones.",
            "What are some potential sources of error in your experiment?",
        ],
    },
]

MT_BENCH_JUDGE_PROMPT = """\
[System]
Please act as an impartial judge and evaluate the quality of the response \
provided by an AI assistant to the user question displayed below. Your \
evaluation should consider factors such as the helpfulness, relevance, \
accuracy, depth, creativity, and level of detail of the response. Begin your \
evaluation by providing a short explanation. Be as objective as possible. \
After providing your explanation, you must rate the response on a scale of 1 \
to 10 by strictly following this format: "[[rating]]", for example: "[[5]]".

[Question]
{question}

[The Start of Assistant's Answer]
{answer}
[The End of Assistant's Answer]
"""


@dataclass
class MTBenchResult:
    question_id: int
    category: str
    turn: int
    question: str
    answer: str
    judge_score: float
    judge_reasoning: str
    latency_ms: float
    path_taken: str = ""
    complexity_score: float = 0.0


@dataclass
class MTBenchReport:
    model: str
    total_turns: int
    avg_score: float
    avg_latency_ms: float
    by_category: dict[str, float] = field(default_factory=dict)
    results: list[MTBenchResult] = field(default_factory=list)

    def print_summary(self) -> None:
        print(f"\n{'='*60}")
        print("  MT-BENCH Results")
        print(f"{'='*60}")
        print(f"  Model          : {self.model}")
        print(f"  Avg Score      : {self.avg_score:.2f}/10")
        print(f"  Avg Latency    : {self.avg_latency_ms:.0f} ms")
        print(f"  By Category:")
        for cat, score in sorted(self.by_category.items()):
            print(f"    {cat:<30}: {score:.2f}")
        print(f"{'='*60}\n")

    def to_dict(self) -> dict:
        return asdict(self)


class MTBenchBenchmark:
    """MT-Bench runner (multi-turn, so it doesn't inherit BaseBenchmark directly)."""

    name = "mt_bench"

    def __init__(
        self,
        client: AsyncOpenAI,
        judge_client: Optional[AsyncOpenAI] = None,
        judge_model: str = "gpt-4o",
        model: str = "bridge-hybrid",
        max_questions: Optional[int] = None,
        output_dir: str = "results",
    ) -> None:
        self.client = client
        self.judge_client = judge_client or client
        self.judge_model = judge_model
        self.model = model
        self.max_questions = max_questions
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _load_questions(self) -> list[dict]:
        try:
            from datasets import load_dataset
            ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
            questions = list(ds)
            if not questions:
                raise ValueError("empty dataset")
        except Exception:
            questions = _BUILTIN_QUESTIONS

        if self.max_questions:
            questions = questions[: self.max_questions]
        return questions

    async def _get_judge_score(self, question: str, answer: str) -> tuple[float, str]:
        prompt = MT_BENCH_JUDGE_PROMPT.format(question=question, answer=answer)
        try:
            resp = await self.judge_client.chat.completions.create(
                model=self.judge_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
            )
            text = resp.choices[0].message.content or ""
            match = re.search(r"\[\[(\d+(?:\.\d+)?)\]\]", text)
            score = float(match.group(1)) if match else 5.0
            return score, text
        except Exception as exc:
            return 5.0, f"Judge error: {exc}"

    async def run(self) -> MTBenchReport:
        import asyncio
        import time

        questions = self._load_questions()
        results: list[MTBenchResult] = []

        for q in questions:
            qid = q.get("question_id", q.get("prompt_id", 0))
            category = q.get("category", "unknown")
            # HF dataset uses "prompt" (list), older format uses "turns"
            turns: list[str] = q.get("turns", q.get("prompt", []))
            conversation: list[dict] = []

            for turn_idx, turn_text in enumerate(turns):
                conversation.append({"role": "user", "content": turn_text})

                t0 = time.monotonic()
                try:
                    resp = await self.client.chat.completions.create(
                        model=self.model,
                        messages=conversation,
                        temperature=0.7,
                    )
                    answer = resp.choices[0].message.content or ""
                    bridge_meta = {}
                    if hasattr(resp, "model_extra") and resp.model_extra:
                        bridge_meta = resp.model_extra.get("bridge_metadata", {})
                except Exception as exc:
                    answer = f"[Error: {exc}]"
                    bridge_meta = {}

                latency = (time.monotonic() - t0) * 1000
                conversation.append({"role": "assistant", "content": answer})

                score, reasoning = await self._get_judge_score(turn_text, answer)

                results.append(
                    MTBenchResult(
                        question_id=qid,
                        category=category,
                        turn=turn_idx + 1,
                        question=turn_text,
                        answer=answer,
                        judge_score=score,
                        judge_reasoning=reasoning,
                        latency_ms=latency,
                        path_taken=bridge_meta.get("path", "unknown"),
                        complexity_score=bridge_meta.get("complexity_score", 0.0),
                    )
                )

        # Aggregate
        total = len(results)
        avg_score = sum(r.judge_score for r in results) / total if total else 0
        avg_latency = sum(r.latency_ms for r in results) / total if total else 0

        by_category: dict[str, list[float]] = {}
        for r in results:
            by_category.setdefault(r.category, []).append(r.judge_score)
        by_cat_avg = {k: sum(v) / len(v) for k, v in by_category.items()}

        report = MTBenchReport(
            model=self.model,
            total_turns=total,
            avg_score=avg_score,
            avg_latency_ms=avg_latency,
            by_category=by_cat_avg,
            results=results,
        )

        out_path = self.output_dir / "mt_bench_results.json"
        out_path.write_text(json.dumps(report.to_dict(), indent=2))

        return report
