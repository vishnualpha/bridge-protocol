"""
Real-world comparison: Bridge vs Baseline (gpt-4.1 direct)
Measures: latency, token usage, output quality, cost estimate
"""

import asyncio
import time
import os
import sys
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

BRIDGE_URL = "http://localhost:8000/v1"
BASELINE_URL = os.getenv("REASONING_BASE_URL", "https://api.openai.com/v1")
BASELINE_KEY = os.getenv("REASONING_API_KEY", "")
BASELINE_MODEL = os.getenv("REASONING_MODEL", "gpt-4.1")

# GPT-4.1 pricing (as of 2025): $2/M input, $8/M output tokens
GPT4_INPUT_COST_PER_TOKEN  = 2.0 / 1_000_000
GPT4_OUTPUT_COST_PER_TOKEN = 8.0 / 1_000_000

TASKS = [
    {
        "name": "Tech Blog Post",
        "type": "long-form writing",
        "prompt": (
            "Write a detailed, engaging blog post (600-800 words) titled "
            "'Why Every Developer Should Learn Systems Programming in 2025'. "
            "Cover: memory management, performance, career value, and practical starting points. "
            "Use subheadings, concrete examples, and an engaging tone."
        ),
    },
    {
        "name": "Structured JSON Resume",
        "type": "structured output",
        "prompt": (
            "Generate a complete, realistic JSON resume for a senior software engineer "
            "with 8 years of experience specializing in distributed systems. "
            "Include: personal info, summary, work experience (3 jobs), education, "
            "skills, projects, and certifications. Use proper JSON structure."
        ),
    },
    {
        "name": "Product Spec Document",
        "type": "long-form structured writing",
        "prompt": (
            "Write a product requirements document (PRD) for a real-time collaborative "
            "code editor. Include: overview, problem statement, user personas, "
            "functional requirements (at least 8), non-functional requirements, "
            "success metrics, and out-of-scope items. Format with clear sections and bullet points."
        ),
    },
    {
        "name": "REST API Server",
        "type": "code generation",
        "prompt": (
            "Write a complete Python FastAPI application for a task management REST API. "
            "Include: POST /tasks (create), GET /tasks (list with filtering), "
            "GET /tasks/{id}, PUT /tasks/{id} (update), DELETE /tasks/{id}. "
            "Use Pydantic models for validation, in-memory storage, proper HTTP status codes, "
            "and include a brief usage example."
        ),
    },
]


async def run_single(client, model, prompt, label):
    t0 = time.monotonic()
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    latency = (time.monotonic() - t0) * 1000
    content = resp.choices[0].message.content or ""

    # Token counts from response
    usage = resp.usage
    input_tokens  = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0

    # Bridge metadata
    bridge_meta = {}
    if hasattr(resp, "model_extra") and resp.model_extra:
        bridge_meta = resp.model_extra.get("bridge_metadata", {})

    cloud_tokens = bridge_meta.get("cloud_tokens_approx", input_tokens + output_tokens)
    path = bridge_meta.get("path", "direct")
    complexity = bridge_meta.get("complexity_score", 0.0)

    return {
        "label": label,
        "latency_ms": latency,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cloud_tokens": cloud_tokens,
        "output_len": len(content),
        "word_count": len(content.split()),
        "path": path,
        "complexity": complexity,
        "content": content,
    }


def cost_estimate(cloud_tokens, output_tokens, is_bridge=False):
    """
    Baseline: pays for full input + output at cloud rates.
    Bridge: pays only for cloud_tokens (blueprint) at cloud rates;
            local inference is ~$0 (runs on your hardware).
    """
    if is_bridge:
        # Only blueprint tokens hit the cloud
        return cloud_tokens * GPT4_OUTPUT_COST_PER_TOKEN
    else:
        return (cloud_tokens * GPT4_INPUT_COST_PER_TOKEN +
                output_tokens * GPT4_OUTPUT_COST_PER_TOKEN)


async def main():
    bridge_client = AsyncOpenAI(base_url=BRIDGE_URL, api_key="bridge", timeout=600.0)
    baseline_client = AsyncOpenAI(base_url=BASELINE_URL, api_key=BASELINE_KEY, timeout=120.0)

    print("\n" + "="*70)
    print("  BRIDGE PROTOCOL — Real-World Comparison")
    print("  Bridge (gpt-4.1 blueprint + Qwen3-1.7B local) vs Baseline (gpt-4.1)")
    print("="*70)

    total_bridge_cost = 0.0
    total_baseline_cost = 0.0
    total_bridge_latency = 0.0
    total_baseline_latency = 0.0

    for task in TASKS:
        print(f"\n{'─'*70}")
        print(f"  TASK: {task['name']}  [{task['type']}]")
        print(f"{'─'*70}")

        # Run both in parallel
        bridge_r, baseline_r = await asyncio.gather(
            run_single(bridge_client, "bridge-hybrid", task["prompt"], "Bridge"),
            run_single(baseline_client, BASELINE_MODEL, task["prompt"], "Baseline"),
        )

        b_cost = cost_estimate(bridge_r["cloud_tokens"], bridge_r["output_tokens"], is_bridge=True)
        base_cost = cost_estimate(baseline_r["cloud_tokens"], baseline_r["output_tokens"], is_bridge=False)

        token_savings_pct = (1 - bridge_r["cloud_tokens"] / max(baseline_r["cloud_tokens"], 1)) * 100
        cost_savings_pct  = (1 - b_cost / max(base_cost, 1e-9)) * 100
        latency_delta_pct = (bridge_r["latency_ms"] - baseline_r["latency_ms"]) / baseline_r["latency_ms"] * 100

        total_bridge_cost    += b_cost
        total_baseline_cost  += base_cost
        total_bridge_latency += bridge_r["latency_ms"]
        total_baseline_latency += baseline_r["latency_ms"]

        print(f"  {'Metric':<28} {'Bridge':>14} {'Baseline':>14} {'Delta':>12}")
        print(f"  {'─'*68}")
        print(f"  {'Latency (ms)':<28} {bridge_r['latency_ms']:>14,.0f} {baseline_r['latency_ms']:>14,.0f} {latency_delta_pct:>+11.1f}%")
        print(f"  {'Output words':<28} {bridge_r['word_count']:>14,} {baseline_r['word_count']:>14,}")
        print(f"  {'Cloud tokens used':<28} {bridge_r['cloud_tokens']:>14,.0f} {baseline_r['cloud_tokens']:>14,.0f} {token_savings_pct:>+11.1f}%")
        print(f"  {'Est. cost (USD)':<28} ${b_cost:>13.5f} ${base_cost:>13.5f} {cost_savings_pct:>+11.1f}%")
        print(f"  {'Path taken':<28} {bridge_r['path']:>14} {'direct':>14}")
        print(f"  {'Complexity score':<28} {bridge_r['complexity']:>14.2f} {'—':>14}")

        # Show first 200 chars of each output
        print(f"\n  Bridge output preview:")
        print(f"  {bridge_r['content'][:300].replace(chr(10), ' ')[:280]}...")
        print(f"\n  Baseline output preview:")
        print(f"  {baseline_r['content'][:300].replace(chr(10), ' ')[:280]}...")

    # Summary
    total_savings = (1 - total_bridge_cost / max(total_baseline_cost, 1e-9)) * 100
    total_lat_delta = (total_bridge_latency - total_baseline_latency) / total_baseline_latency * 100

    print(f"\n{'='*70}")
    print(f"  SUMMARY ACROSS {len(TASKS)} TASKS")
    print(f"{'='*70}")
    print(f"  {'Metric':<35} {'Bridge':>12} {'Baseline':>12} {'Delta':>10}")
    print(f"  {'─'*69}")
    print(f"  {'Total latency (ms)':<35} {total_bridge_latency:>12,.0f} {total_baseline_latency:>12,.0f} {total_lat_delta:>+9.1f}%")
    print(f"  {'Total est. cost (USD)':<35} ${total_bridge_cost:>11.4f} ${total_baseline_cost:>11.4f} {total_savings:>+9.1f}%")
    print(f"{'='*70}\n")

    print(f"  Pricing model used:")
    print(f"    Baseline: full cloud input+output @ GPT-4.1 rates ($2/$8 per 1M tokens)")
    print(f"    Bridge:   only blueprint tokens hit cloud; local inference is $0")
    print(f"              (runs on your Apple Silicon — electricity cost only)\n")


if __name__ == "__main__":
    asyncio.run(main())
