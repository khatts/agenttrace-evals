"""Quickstart: trace any agent with tools — no LLM required."""

from agenttrace import TraceStore, TracingWrapper, EvalAgent


class MyAgent:
    """A simple agent that uses tools to answer questions."""

    def __init__(self):
        self.tools = {
            "search": self.search,
            "calculate": self.calculate,
        }

    def search(self, query: str) -> str:
        return f"Results for '{query}': python is a programming language"

    def calculate(self, expression: str) -> str:
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            raise ValueError(f"Invalid expression: {expression}")
        return str(eval(expression))

    def run(self, input_data: str, **kwargs) -> str:
        search_result = self.tools["search"](input_data)
        answer = self.tools["calculate"]("42 * 17")
        return f"{search_result}. Also, 42 * 17 = {answer}."


# --- Trace the agent ---
store = TraceStore("demo_traces.db")
agent = MyAgent()
traced = TracingWrapper(agent, store=store, agent_name="MyAgent")

result = traced.run("what is python?")
print(f"Output: {result}")
print(f"Run ID: {traced.run_id}\n")

# --- Evaluate the run ---
evaluator = EvalAgent(store=store)
eval_result = evaluator.evaluate(traced.run_id)
print(f"Score: {eval_result['score']}")
print(f"Issues: {eval_result['issues']}\n")

# --- Full debug dump ---
print(evaluator.debug(traced.run_id))
