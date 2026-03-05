"""Example: an agent that hits tool errors — shows how EvalAgent catches issues."""

from agenttrace import TraceStore, TracingWrapper, EvalAgent


class BuggyAgent:
    def __init__(self):
        self.tools = {
            "divide": self.divide,
            "lookup": self.lookup,
        }

    def divide(self, a: float, b: float) -> str:
        return str(a / b)  # will raise on b=0

    def lookup(self, key: str) -> str:
        data = {"name": "Alice"}
        return data[key]  # will raise on missing key

    def run(self, input_data: str, **kwargs) -> str:
        self.tools["lookup"]("name")       # succeeds
        self.tools["divide"](10, 0)        # fails: ZeroDivisionError
        return "done"


store = TraceStore("demo_traces.db")
agent = BuggyAgent()
traced = TracingWrapper(agent, store=store, agent_name="BuggyAgent")

try:
    traced.run("test error handling")
except ZeroDivisionError:
    print("Agent crashed (expected)\n")

evaluator = EvalAgent(store=store)
eval_result = evaluator.evaluate(traced.run_id)
print(f"Score: {eval_result['score']}")
print(f"Issues: {eval_result['issues']}\n")
print(evaluator.debug(traced.run_id))
