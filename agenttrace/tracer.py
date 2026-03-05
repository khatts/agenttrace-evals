import traceback
import time
from typing import Any, Callable

from .store import TraceStore


class TracingWrapper:
    """Wraps an agent, intercepts tool calls and logs, stores traces in SQLite."""

    def __init__(self, agent, store: TraceStore | None = None, agent_name: str | None = None):
        self.agent = agent
        self.store = store or TraceStore()
        self.agent_name = agent_name or type(agent).__name__
        self._run_id: str | None = None

    @property
    def run_id(self) -> str | None:
        return self._run_id

    def run(self, input_data: str, **kwargs) -> str:
        self._run_id = self.store.create_run(self.agent_name, input_data)
        self.store.log_event(self._run_id, "input", {"content": input_data, **kwargs})

        try:
            # Wrap tools if the agent exposes them
            original_tools = self._patch_tools()

            result = self.agent.run(input_data, **kwargs)

            self.store.log_event(self._run_id, "output", {"content": str(result)})
            self.store.finish_run(self._run_id, "completed", str(result))
            return result

        except Exception as e:
            self.store.log_event(self._run_id, "error", {
                "error": str(e),
                "traceback": traceback.format_exc(),
            })
            self.store.finish_run(self._run_id, "failed", str(e))
            raise
        finally:
            self._restore_tools(original_tools if 'original_tools' in dir() else {})

    def _patch_tools(self) -> dict[str, Callable]:
        """If agent has a `tools` dict, wrap each tool to trace its execution."""
        original = {}
        tools = getattr(self.agent, "tools", None)
        if not isinstance(tools, dict):
            return original

        for name, fn in tools.items():
            original[name] = fn
            tools[name] = self._traced_tool(name, fn)
        return original

    def _restore_tools(self, original: dict[str, Callable]):
        tools = getattr(self.agent, "tools", None)
        if isinstance(tools, dict):
            tools.update(original)

    def _traced_tool(self, tool_name: str, fn: Callable) -> Callable:
        def wrapper(*args, **kwargs) -> Any:
            self.store.log_event(self._run_id, "tool_call", {
                "tool": tool_name,
                "args": _safe_serialize(args),
                "kwargs": _safe_serialize(kwargs),
            })
            start = time.monotonic()
            try:
                result = fn(*args, **kwargs)
                elapsed = time.monotonic() - start
                self.store.log_event(self._run_id, "tool_result", {
                    "tool": tool_name,
                    "result": _safe_serialize(result),
                    "duration_ms": round(elapsed * 1000, 2),
                })
                return result
            except Exception as e:
                elapsed = time.monotonic() - start
                self.store.log_event(self._run_id, "tool_error", {
                    "tool": tool_name,
                    "error": str(e),
                    "traceback": traceback.format_exc(),
                    "duration_ms": round(elapsed * 1000, 2),
                })
                raise
        return wrapper

    def log(self, message: str, level: str = "info"):
        """Manual logging into the current trace."""
        if self._run_id:
            self.store.log_event(self._run_id, "log", {"level": level, "message": message})


def _safe_serialize(obj) -> Any:
    try:
        if isinstance(obj, (str, int, float, bool, type(None))):
            return obj
        if isinstance(obj, (list, tuple)):
            return [_safe_serialize(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): _safe_serialize(v) for k, v in obj.items()}
        return str(obj)
    except Exception:
        return "<unserializable>"
