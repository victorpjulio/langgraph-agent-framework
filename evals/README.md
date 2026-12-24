# Supervisor Routing Eval

Two tools for measuring how well a supervisor routes questions to the correct worker.

## 1. `supervisor_routing.py` — agent-specific (existing)

Run against a real agent config with its real workers and tools. Used by
consumer repos (`langgraph-agent-libby`, `langgraph-agent-opie`).

```bash
cd ../langgraph-agent-libby && export LIBBY_MODEL_API_KEY=... \
    LIBBY_MODEL_BASE_URL=http://localhost:8000/v1 \
    LIBBY_EMBED_BASE_URL=http://localhost:8000/v1
uv run python ../langgraph-agent-framework/scripts/eval/supervisor_routing.py \
    --agents-dir agents --agent libby \
    --questions evals/routing.json --set heldout -n 5

# Compare models:
uv run python ../langgraph-agent-framework/scripts/eval/supervisor_routing.py \
    --agents-dir agents --agent libby \
    --questions evals/routing.json --set heldout \
    --model '{"provider":"ollama","model":"qwen3.8","kwargs":{"base_url":"http://localhost:11434/v1"}}'
```

| Flag | Meaning |
|------|---------|
| `--model` | Supervisor model config as JSON — overrides the model used to compile the graph |
| `--questions` | Question JSON file (your agent's own routing questions) |
| `--set` | Filter by question set: `tuning` (used for prompt work) or `heldout` (never tuned on) |
| `-n` | Runs per question (default 3) |

**What it measures:**
- **Routing accuracy**: share of first decisions that name the expected worker
- **Step-one FINISH rate**: supervisor answering from its own knowledge without asking any worker (invented answer)

## 2. `supervisor_routing_eval.py` — framework-level (F-2, v0.20)

Self-contained framework eval. Creates a minimal supervisor with two synthetic
workers (`network`, `security`), mocks the workers' internal logic, and lets you
swap only the supervisor's model.

```bash
cd langgraph-agent-framework
uv run python scripts/eval/supervisor_routing_eval.py
uv run python scripts/eval/supervisor_routing_eval.py --model '{"provider":"ollama","model":"qwen3.8","kwargs":{"base_url":"http://localhost:11434/v1"}}' -n 5
uv run python scripts/eval/supervisor_routing_eval.py --set heldout -n 5
```

| Flag | Meaning |
|------|---------|
| `--model` | Supervisor model config as JSON |
| `--questions` | Custom question file (JSON with `{"questions": [...]}`) |
| `--set` | Question set filter: `infrastructure`, `tuning`, `heldout` |
| `-n` | Runs per question (default 3) |
| `--mock-workers` | Use synthetic worker graphs (default) |
| `--no-mock-workers` | Use real worker agent configs |

### Why synthetic workers?

Workers are mocked so the only variable is the supervisor's model. This isolates
routing accuracy from worker answer quality — a worker might give a wrong answer
for a model-independent reason, inflating the perceived routing error. With
mocked workers, the eval measures **pure routing accuracy**: did the supervisor
pick the right worker to consult?

## Shared question set

`evals/questions.json` contains 12 infrastructure questions (6 network, 6
security) — the baseline set used across models. The `tuning` set (4 questions)
is used for prompt work; the `heldout` set (8 questions) is never used for
tuning, giving an unbiased accuracy estimate.

## Common patterns

### Comparing two models (bash loop)

```bash
for model in qwen3.8 qwen3.5-9b; do
    echo "=== $model ==="
    uv run python scripts/eval/supervisor_routing_eval.py \
        --model "{\"provider\":\"ollama\",\"model\":\"$model\",\"kwargs\":{\"base_url\":\"http://localhost:11434/v1\"}}" \
        --set heldout -n 5
    echo
done
```

### Regenerating PROJECT.md numbers

```bash
# For your own agent:
cd ../langgraph-agent-opie && uv run python scripts/eval/supervisor_routing.py \
    --agents-dir agents --agent opie \
    --questions evals/routing.json --set heldout -n 10
```

### Writing a new question

Questions are JSON with these fields:

```json
{"q": "question text", "expect": "worker_name_or_substring", "set": "tuning|heldout"}
```

- `expect`: the supervisor's `next` field should contain this string
  (e.g. `"network"` matches `"network"` and `"networking"`)
- `set`: `"tuning"` if the question was used during prompt development;
  `"heldout"` if the question was written after and never seen during tuning
