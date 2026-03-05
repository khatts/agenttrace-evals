# agenttrace-evals

Trace and evaluate any AI agent. LLM-agnostic. Zero dependencies beyond Python stdlib.

Wrap your agent, capture every tool call, log, and error into a local SQLite database, then run evaluations to score and debug agent runs.

## Install

```bash
git clone https://github.com/your-username/agenttrace-evals.git
cd agenttrace-evals
```

No dependencies needed — uses only Python standard library (sqlite3, json, uuid).

For the OpenAI example only:
```bash
pip install openai
```

## Quickstart

```python
from agenttrace import TraceStore, TracingWrapper, EvalAgent

# Your agent — any class with a run() method and a tools dict
class MyAgent:
    def __init__(self):
        self.tools = {"search": self.search}

    def search(self, query: str) -> str:
        return f"Results for '{query}'"

    def run(self, input_data: str, **kwargs) -> str:
        return self.tools["search"](input_data)

# Trace it
store = TraceStore("traces.db")
traced = TracingWrapper(MyAgent(), store=store)
result = traced.run("hello world")

# Evaluate it
evaluator = EvalAgent(store=store)
print(evaluator.evaluate(traced.run_id))
print(evaluator.debug(traced.run_id))
```

## How It Works

```
┌──────────┐      ┌─────────────────┐      ┌───────────┐
│  Your    │      │ TracingWrapper   │      │ TraceStore│
│  Agent   │◄────►│                 │─────►│ (SQLite)  │
│          │      │ intercepts tool │      │           │
│ .run()   │      │ calls, logs,    │      │ runs      │
│ .tools{} │      │ errors          │      │ events    │
└──────────┘      └─────────────────┘      │ evals     │
                                           └─────┬─────┘
                                                 │
                                           ┌─────▼─────┐
                                           │ EvalAgent │
                                           │           │
                                           │ score +   │
                                           │ debug     │
                                           └───────────┘
```

## Agent Contract

Your agent just needs two things:

| Attribute | Type | Required | Purpose |
|-----------|------|----------|---------|
| `run(input_data: str) -> str` | method | Yes | Entry point — takes input, returns output |
| `tools` | `dict[str, callable]` | No | If present, each tool call is automatically traced |

That's it. Works with OpenAI, Anthropic, LangChain, local models, or no LLM at all.

## Architecture

### TraceStore (`agenttrace/store.py`)

SQLite storage with three tables:

- **`runs`** — one row per agent execution (run_id, agent_name, input, output, status, timestamps)
- **`events`** — ordered trace events for each run (tool_call, tool_result, tool_error, input, output, error, log)
- **`evals`** — evaluation results (score, reasoning, issues)

### TracingWrapper (`agenttrace/tracer.py`)

Wraps your agent transparently:

- Creates a `run_id` on each `.run()` call
- Patches your agent's `tools` dict to intercept every tool call
- Captures: tool arguments, return values, errors, tracebacks, and execution duration
- Restores original tools after the run completes
- Supports manual logging via `traced.log("message")`

### EvalAgent (`agenttrace/evaluator.py`)

The eval agent uses a **pluggable check system**. Each check is a standalone function that takes a trace and returns a `CheckResult(name, score, issues)`. You mix and match rule-based and LLM-based checks.

#### Built-in rule-based checks (no LLM needed)

| Check | Score | Description |
|-------|-------|-------------|
| `check_completion` | 0.0 or 1.0 | Did the run complete without crashing? |
| `check_tool_errors` | 0.0–1.0 | Penalizes -0.3 per tool error |
| `check_output` | 0.0, 0.5, or 1.0 | Was output produced and non-empty? |
| `check_latency` | 0.7 or 1.0 | Flags tool calls taking >5 seconds |

#### LLM-based checks (bring your own judge)

| Check | What it does |
|-------|-------------|
| `make_hallucination_check(judge)` | Uses an LLM to detect claims not supported by tool results |
| `make_accuracy_check(judge, expected)` | Uses an LLM to compare output against a ground-truth answer |

These require a **judge function** — a simple `(str) -> str` callable that sends a prompt to any LLM and returns the response:

```python
from openai import OpenAI
client = OpenAI()

def judge(prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content
```

The judge function works with any LLM provider:

```python
# Anthropic
def judge(prompt: str) -> str:
    return anthropic_client.messages.create(...).content[0].text

# Local model (Ollama, vLLM, etc.)
def judge(prompt: str) -> str:
    return my_local_llm(prompt)
```

#### Configuring checks and weights

```python
from agenttrace import (
    EvalAgent, check_completion, check_tool_errors, check_output,
    make_hallucination_check, make_accuracy_check,
)

# Default: rule-based checks only
evaluator = EvalAgent(store=store)

# Custom: add LLM checks with weights
evaluator = EvalAgent(
    store=store,
    checks=[
        check_completion,
        check_tool_errors,
        check_output,
        make_hallucination_check(judge),
        make_accuracy_check(judge, expected="Paris is the capital of France"),
    ],
    weights={
        "hallucination": 3.0,   # weight hallucination heavily
        "accuracy": 2.0,        # accuracy matters more than default
        "completion": 1.0,      # default weight
    },
)

result = evaluator.evaluate(run_id)
# result["checks"] -> per-check scores
# result["score"]  -> weighted average
```

#### Writing custom checks

```python
from agenttrace import CheckResult

def check_profanity(trace: dict) -> CheckResult:
    output = trace["run"]["output"] or ""
    bad_words = ["damn", "hell"]
    found = [w for w in bad_words if w in output.lower()]
    if found:
        return CheckResult("profanity", 0.0, [f"Found: {', '.join(found)}"])
    return CheckResult("profanity", 1.0)

evaluator = EvalAgent(store=store, checks=[check_profanity, ...])
```

#### Scoring

Each check produces an independent 0.0–1.0 score. The overall score is a **weighted average** across all checks. Default weight is 1.0. Set higher weights for checks that matter more.

The eval agent provides:
- **`evaluate(run_id)`** — returns `{score, checks, issues, reasoning}`
- **`debug(run_id)`** — returns a full human-readable trace dump with timestamps, event data, and eval results

## Querying Past Traces

### From Python

```python
store = TraceStore("traces.db")

# List all runs
for run in store.list_runs():
    print(run["run_id"], run["status"], run["agent_name"])

# Get full trace
trace = store.get_full_trace("your_run_id")

# Get eval
eval_result = store.get_eval("your_run_id")
```

### From SQLite CLI

```bash
sqlite3 traces.db "SELECT run_id, status, agent_name FROM runs;"
sqlite3 traces.db "SELECT timestamp, event_type, data FROM events WHERE run_id='abc123';"
```

## Sample Output

### Successful run

```
Output: Results for 'what is python?': python is a programming language. Also, 42 * 17 = 714.
Run ID: cf778bb1e02b

Score: 1.0
Issues: []

=== Debug Trace: cf778bb1e02b ===
Agent: MyAgent
Status: completed

--- Evaluation ---
Score: 1.0
Issues: []
Reasoning:
Agent: MyAgent
Status: completed
Total events: 6
Overall score: 1.0

Check results:
  [completion] score=1.0 weight=1.0
  [tool_errors] score=1.0 weight=1.0
  [output] score=1.0 weight=1.0
  [latency] score=1.0 weight=1.0

Tool call sequence:
  -> search
  -> calculate
```

### Failed run (tool error)

```
Agent crashed (expected)

Score: 0.42
Issues: ['Run failed with status: failed', "Tool 'divide' errored: division by zero",
         'No output produced']

--- Evaluation ---
Score: 0.42
Check results:
  [completion] score=0.0 weight=1.0
    - Run failed with status: failed
  [tool_errors] score=0.7 weight=1.0
    - Tool 'divide' errored: division by zero
  [output] score=0.0 weight=1.0
    - No output produced
  [latency] score=1.0 weight=1.0

Tool call sequence:
  -> lookup
  -> divide
```

### With hallucination check (LLM-based)

```
Overall score: 0.61

  [completion] score=1.0  issues=[]
  [tool_errors] score=1.0  issues=[]
  [output] score=1.0  issues=[]
  [hallucination] score=0.3  issues=['Claims Paris was founded in 3000 BC by Vikings — not supported by tool results']
  [accuracy] score=0.5  issues=['Output includes fabricated historical claims']
```

## Examples

| File | Description |
|------|-------------|
| `example.py` | Basic usage — no LLM, no dependencies |
| `examples/openai_agent.py` | OpenAI GPT agent with tool use |
| `examples/error_agent.py` | Buggy agent — shows how eval catches failures |
| `examples/llm_eval_agent.py` | Hallucination + accuracy checks with OpenAI as judge |

## License

MIT
