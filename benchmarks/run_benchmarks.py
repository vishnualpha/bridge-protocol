"""
Unified Benchmark Runner

Usage:
  # Run all benchmarks against Bridge server
  python -m benchmarks.run_benchmarks --mode bridge

  # Run against a baseline (e.g. OpenAI directly)
  python -m benchmarks.run_benchmarks --mode baseline \
      --base-url https://api.openai.com/v1 \
      --api-key $OPENAI_API_KEY \
      --model gpt-4o-mini

  # Run specific benchmarks
  python -m benchmarks.run_benchmarks --benchmarks humaneval gsm8k

  # Run with sample limits (fast testing)
  python -m benchmarks.run_benchmarks --max-samples 50 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

log = logging.getLogger(__name__)

ALL_BENCHMARKS = ["humaneval", "mmlu", "gsm8k", "hellaswag", "mt_bench"]


def build_client(base_url: str, api_key: str) -> AsyncOpenAI:
    return AsyncOpenAI(base_url=base_url, api_key=api_key)


async def run_all(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = build_client(args.base_url, args.api_key)

    # Judge client (for MT-Bench) — use reasoning node or same client
    judge_base_url = os.environ.get("REASONING_BASE_URL", "https://api.openai.com/v1")
    judge_api_key = os.environ.get("REASONING_API_KEY", args.api_key)
    judge_model = os.environ.get("REASONING_MODEL", "gpt-4o")
    judge_client = build_client(judge_base_url, judge_api_key)

    selected = args.benchmarks or ALL_BENCHMARKS
    all_reports = {}
    start_total = time.monotonic()

    for bench_name in selected:
        print(f"\n>>> Running benchmark: {bench_name.upper()}")

        if bench_name == "humaneval":
            from .humaneval import HumanEvalBenchmark
            bench = HumanEvalBenchmark(
                client=client,
                model=args.model,
                max_samples=args.max_samples,
                concurrency=args.concurrency,
                output_dir=args.output_dir,
            )
            report = await bench.run()
            report.print_summary()
            all_reports[bench_name] = report.to_dict()

        elif bench_name == "mmlu":
            from .mmlu import MMLUBenchmark
            # Optionally limit to a subset of subjects for speed
            subjects = args.mmlu_subjects.split(",") if args.mmlu_subjects else None
            bench = MMLUBenchmark(
                client=client,
                model=args.model,
                max_samples=args.max_samples,
                concurrency=args.concurrency,
                output_dir=args.output_dir,
                subjects=subjects,
            )
            report = await bench.run()
            report.print_summary()
            all_reports[bench_name] = report.to_dict()

        elif bench_name == "gsm8k":
            from .gsm8k import GSM8KBenchmark
            bench = GSM8KBenchmark(
                client=client,
                model=args.model,
                max_samples=args.max_samples,
                concurrency=args.concurrency,
                output_dir=args.output_dir,
            )
            report = await bench.run()
            report.print_summary()
            all_reports[bench_name] = report.to_dict()

        elif bench_name == "hellaswag":
            from .hellaswag import HellaSwagBenchmark
            bench = HellaSwagBenchmark(
                client=client,
                model=args.model,
                max_samples=args.max_samples,
                concurrency=args.concurrency,
                output_dir=args.output_dir,
            )
            report = await bench.run()
            report.print_summary()
            all_reports[bench_name] = report.to_dict()

        elif bench_name == "mt_bench":
            from .mt_bench import MTBenchBenchmark
            bench = MTBenchBenchmark(
                client=client,
                judge_client=judge_client,
                judge_model=judge_model,
                model=args.model,
                max_questions=args.max_samples,
                output_dir=args.output_dir,
            )
            report = await bench.run()
            report.print_summary()
            all_reports[bench_name] = report.to_dict()

        else:
            print(f"Unknown benchmark: {bench_name}")

    total_time = time.monotonic() - start_total

    # Write combined report
    combined = {
        "run_config": vars(args),
        "total_wall_time_s": round(total_time, 2),
        "reports": all_reports,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(combined, indent=2))
    print(f"\nAll results saved to {output_dir}/")
    print(f"Summary: {summary_path}")
    print(f"Total wall time: {total_time:.1f}s")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Bridge Protocol Benchmark Runner")

    parser.add_argument(
        "--mode",
        choices=["bridge", "baseline"],
        default="bridge",
        help="'bridge' = point at local Bridge server; 'baseline' = direct API",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override API base URL. Defaults: bridge=http://localhost:8000/v1, baseline=OpenAI",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "bridge"),
        help="API key for the target server",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to use. Default: bridge-hybrid (bridge) or gpt-4o-mini (baseline)",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=ALL_BENCHMARKS,
        default=None,
        help="Which benchmarks to run (default: all)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit samples per benchmark (useful for quick tests)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Parallel requests per benchmark",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to save JSON results",
    )
    parser.add_argument(
        "--mmlu-subjects",
        default=None,
        help="Comma-separated MMLU subject names (default: all 57)",
    )

    args = parser.parse_args()

    # Resolve defaults
    if args.base_url is None:
        args.base_url = (
            "http://localhost:8000/v1"
            if args.mode == "bridge"
            else "https://api.openai.com/v1"
        )
    if args.model is None:
        args.model = "bridge-hybrid" if args.mode == "bridge" else "gpt-4o-mini"

    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
