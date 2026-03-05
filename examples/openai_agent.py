"""Example: OpenAI-powered agent with tool use, traced and evaluated.

Requires:
    pip install openai
    export OPENAI_API_KEY="sk-..."
"""

import json
from openai import OpenAI
from agenttrace import TraceStore, TracingWrapper, EvalAgent


def get_weather(city: str) -> str:
    """Simulated weather lookup."""
    data = {"london": "15°C, cloudy", "tokyo": "22°C, sunny", "new york": "18°C, rainy"}
    return data.get(city.lower(), f"No data for {city}")


def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "Error: invalid characters"
    return str(eval(expression))


TOOL_MAP = {"get_weather": get_weather, "calculate": calculate}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
]


class OpenAIAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model
        self.tools = dict(TOOL_MAP)

    def run(self, input_data: str, **kwargs) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful assistant. Use tools when needed."},
            {"role": "user", "content": input_data},
        ]

        for _ in range(5):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
            )
            msg = response.choices[0].message

            if not msg.tool_calls:
                return msg.content or ""

            messages.append(msg)
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments)
                result = self.tools[fn_name](**fn_args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

        return messages[-1].get("content", "")


if __name__ == "__main__":
    store = TraceStore("demo_traces.db")
    agent = OpenAIAgent()
    traced = TracingWrapper(agent, store=store, agent_name="OpenAIAgent")

    query = "What's the weather in London and what is 42 * 17?"
    print(f"Query: {query}\n")

    result = traced.run(query)
    print(f"Output: {result}")
    print(f"Run ID: {traced.run_id}\n")

    evaluator = EvalAgent(store=store)
    eval_result = evaluator.evaluate(traced.run_id)
    print(f"Score: {eval_result['score']}")
    print(f"Issues: {eval_result['issues']}\n")
    print(evaluator.debug(traced.run_id))
