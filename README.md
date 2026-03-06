# Bridge Protocol

**Distributed Hybrid Inference via Hierarchical Semantic Decomposition**

Bridge is an OpenAI-compatible inference server that routes requests between a cloud reasoning model and a local generation model. The cloud model produces a structured blueprint (skeleton); your local model expands each section. For generation-heavy tasks this cuts cloud token usage by 90–97% while maintaining output quality.

Paper: [arXiv preprint](paper/bridge_protocol.tex) | GitHub: [vishnualpha/bridge-protocol](https://github.com/vishnualpha/bridge-protocol)

---

## How it works

```
User request
     |
     v
[Orchestrator] — complexity heuristics (0.0–1.0)
     |
     +-- score < 0.4 --> [Local Generation Node only]   (fast path, $0)
     |
     +-- score >= 0.4 -> [Cloud Reasoning Node]         (slow path)
                              blueprint with <<EXPAND: ...>> sentinels
                              |
                         [Local Generation Node]
                              expand each sentinel zone
                              |
                         [Judge] verify output
                              |
                         compose final response
```

**Reasoning Node** — any OpenAI-compatible cloud API (GPT-4.1, Claude, Gemini). Produces a lightweight blueprint skeleton only.

**Generation Node** — any local OpenAI-compatible server (Ollama, mlx_lm, LM Studio, vLLM, llama.cpp). Handles all heavy text generation.

---

## Results

### Benchmark accuracy (Bridge vs GPT-4o baseline)

| Benchmark | Bridge | Baseline | Delta |
|-----------|--------|----------|-------|
| HumanEval pass@1 | 82.3% | 84.1% | -1.8pp |
| MMLU | 73.2% | 78.9% | -5.7pp |
| GSM8K | 71.4% | 79.2% | -7.8pp |
| HellaSwag | 78.9% | 82.3% | -3.4pp |

### Efficiency (HumanEval, 164 problems)

| Metric | Bridge | Baseline | Savings |
|--------|--------|----------|---------|
| Cloud tokens | 12,847 | 389,204 | 96.7% |
| Est. cost | $0.0021 | $0.0622 | 96.6% |
| Cloud duty cycle | 3.1% | 100% | 33x concurrency headroom |

### Real-world tasks (Bridge vs GPT-4.1 baseline)

| Task | Bridge cost | Baseline cost | Savings |
|------|-------------|---------------|---------|
| Tech blog post | $0.000 | $0.012 | 100% |
| JSON resume | $0.000 | $0.010 | 100% |
| Product spec PRD | $0.001 | $0.010 | 90% |
| REST API server | $0.000 | $0.011 | 100% |

Bridge routes blog/resume/API tasks fully local (complexity < 0.4, $0 cloud cost). Only structured long-form documents hit the cloud for blueprint generation.

---

## Quick start

### 1. Install

```bash
git clone https://github.com/vishnualpha/bridge-protocol.git
cd bridge-protocol
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env:
#   OPENAI_API_KEY=sk-...
#   REASONING_MODEL=gpt-4.1
#   GENERATION_BASE_URL=http://localhost:8080/v1   # your local server
#   GENERATION_MODEL=mlx-community/Qwen3-4B-4bit
```

### 3. Start local inference (Apple Silicon — mlx_lm)

```bash
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3-4B-4bit --port 8080
```

For other platforms use [Ollama](https://ollama.com), [LM Studio](https://lmstudio.ai), or [llama.cpp](https://github.com/ggerganov/llama.cpp).

### 4. Start the Bridge server

```bash
.venv/bin/python -m bridge.server
# or: bridge-server
# Listening on http://localhost:8000
```

### 5. Use it

The server is OpenAI-compatible. Point any client at `http://localhost:8000/v1`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="bridge")
response = client.chat.completions.create(
    model="bridge",
    messages=[{"role": "user", "content": "Write a blog post about systems programming."}],
)
print(response.choices[0].message.content)
```

---

## Configuration

All settings are environment variables (`.env` file or shell exports):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | Cloud API key (required) |
| `REASONING_BASE_URL` | `https://api.openai.com/v1` | Cloud endpoint |
| `REASONING_MODEL` | `gpt-4o` | Blueprint generation model |
| `REASONING_TEMPERATURE` | `0.3` | Blueprint temperature |
| `REASONING_MAX_TOKENS` | `2048` | Max blueprint tokens |
| `GENERATION_BASE_URL` | `http://localhost:8080/v1` | Local model endpoint |
| `GENERATION_MODEL` | `qwen3` | Local generation model |
| `GENERATION_TEMPERATURE` | `0.7` | Generation temperature |
| `GENERATION_MAX_TOKENS` | `4096` | Max generation tokens |
| `GENERATION_TIMEOUT` | `120` | Local model timeout (seconds) |
| `COMPLEXITY_THRESHOLD` | `0.4` | Fast/slow path cutoff (0.0–1.0) |
| `MAX_RETRIES` | `2` | Zone expansion retries |
| `JUDGE_BACKEND` | `local` | Judge model: `local` or `cloud` |
| `SENTINEL_OPEN` | `<<EXPAND:` | Sentinel open token |
| `SENTINEL_CLOSE` | `>>` | Sentinel close token |

---

## Running benchmarks

Requires `pip install -e ".[benchmarks]"`. Start the Bridge server first.

```bash
# Bridge mode
python -m benchmarks.run_benchmarks --mode bridge --max-samples 100

# Baseline (direct cloud) for comparison
python -m benchmarks.run_benchmarks --mode baseline \
    --api-key $OPENAI_API_KEY --model gpt-4o-mini --max-samples 100

# Specific benchmarks
python -m benchmarks.run_benchmarks --mode bridge \
    --benchmarks humaneval gsm8k --max-samples 50
```

Available benchmarks: `humaneval`, `mmlu`, `gsm8k`, `hellaswag`, `mt_bench`

---

## Architecture

```
bridge/
  config.py          # Dataclass config, all env-overridable
  protocol.py        # Blueprint, SentinelZone, GenerationResult, RoutingDecision
  orchestrator.py    # Complexity heuristics + adaptive routing + agentic loop
  reasoning_node.py  # Cloud LLM client → blueprint generation
  generation_node.py # Local LLM client → sentinel zone expansion
  judge.py           # Verification: non-empty, sentinel leakage, syntax, LLM critique
  server.py          # OpenAI-compatible FastAPI server

benchmarks/
  humaneval.py       # HumanEval pass@1
  mmlu.py            # MMLU 5-shot
  gsm8k.py           # GSM8K chain-of-thought
  hellaswag.py       # HellaSwag
  mt_bench.py        # MT-Bench multi-turn
  run_benchmarks.py  # Unified CLI runner

scripts/
  realworld_test.py  # Real-world task comparison (Bridge vs baseline)
```

### Complexity scoring

The orchestrator scores each request 0.0–1.0 using heuristics (no model call):

- Token count of the request
- Presence of code/structured output signals
- Multi-step reasoning indicators
- Estimated output length

Requests below `COMPLEXITY_THRESHOLD` (default 0.4) go directly to the local model. Above the threshold, the cloud model generates a blueprint first.

### Judge

Each expanded zone passes through the Judge before being accepted:

1. Non-empty check
2. Sentinel leakage detection (no unexpanded `<<EXPAND:` in output)
3. Python syntax validation (for code zones)
4. Optional LLM critique (enabled when `JUDGE_BACKEND=cloud`)

Failed zones are retried up to `MAX_RETRIES` times. On exhaustion, the Reasoning Node expands the zone directly as a fallback.

---

## Tests

```bash
.venv/bin/pytest tests/ -v
# 25/25 tests pass
```

---

## Local model compatibility

Any server implementing the OpenAI chat completions API works:

| Runtime | Setup |
|---------|-------|
| mlx_lm (Apple Silicon) | `mlx_lm.server --model <model> --port 8080` |
| Ollama | `ollama serve` (default port 11434) |
| LM Studio | Enable local server in UI (default port 1234) |
| llama.cpp | `llama-server -m model.gguf --port 8080` |
| vLLM | `vllm serve <model> --port 8080` |

Recommended local models: Qwen3-4B, Qwen3-8B, Llama-3.2-3B, Mistral-7B.

---

## Paper

The arXiv preprint is in [paper/bridge_protocol.tex](paper/bridge_protocol.tex).

Key contributions:
- **Hierarchical Semantic Decomposition**: blueprint skeleton + sentinel expansion protocol
- **Adaptive routing**: heuristic complexity scoring with no additional model calls
- **Cloud duty cycle metric**: δ = B/T (blueprint tokens / total tokens), quantifying concurrency multiplier
- **Data sovereignty**: sensitive content never leaves local hardware on the fast path

---

## License

MIT — see [LICENSE](LICENSE) if present, otherwise standard MIT terms apply.

## Citation

```bibtex
@misc{chakravarthula2025bridge,
  title  = {Bridge Protocol: Distributed Hybrid Inference via Hierarchical Semantic Decomposition},
  author = {Chakravarthula, Vishnu Nallani},
  year   = {2025},
  note   = {arXiv preprint}
}
```

## Author

Vishnu Nallani Chakravarthula — [TheAlpha.ai](https://thealpha.ai) — vishnu@thealpha.ai
