"""Example: use OpenAI as a judge for hallucination and accuracy checks.

Requires:
    pip install openai
    export OPENAI_API_KEY="sk-..."
"""

from openai import OpenAI
from agenttrace import (
    TraceStore, TracingWrapper, EvalAgent,
    check_completion, check_tool_errors, check_output,
    make_hallucination_check, make_accuracy_check,
)

client = OpenAI()


def judge(prompt: str) -> str:
    """Send a prompt to OpenAI and return the response. This is the only LLM glue needed."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content


# --- A simple agent to evaluate ---

class MyAgent:
    def __init__(self):
        self.tools = {"lookup": self.lookup}

    def lookup(self, city: str) -> str:
        return {"paris": "Capital of France, population 2.1M"}.get(city.lower(), "Unknown")

    def run(self, input_data: str, **kwargs) -> str:
        facts = self.tools["lookup"]("paris")
        # Deliberately adds a hallucinated claim
        return f"{facts}. Paris was founded in 3000 BC by Vikings."


store = TraceStore("demo_traces.db")
traced = TracingWrapper(MyAgent(), store=store, agent_name="HallucinatingAgent")
traced.run("Tell me about Paris")

# --- Evaluate with LLM-based checks ---

evaluator = EvalAgent(
    store=store,
    checks=[
        check_completion,
        check_tool_errors,
        check_output,
        make_hallucination_check(judge),
        make_accuracy_check(judge, expected="Paris is the capital of France with population 2.1M"),
    ],
    weights={
        "completion": 1.0,
        "tool_errors": 1.0,
        "output": 1.0,
        "hallucination": 3.0,   # weight hallucination heavily
        "accuracy": 2.0,
    },
)

result = evaluator.evaluate(traced.run_id)
print(f"Overall score: {result['score']}\n")
for name, check in result["checks"].items():
    print(f"  [{name}] score={check['score']}  issues={check['issues']}")
print(f"\n{evaluator.debug(traced.run_id)}")
