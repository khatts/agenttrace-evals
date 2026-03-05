import json
from dataclasses import dataclass, field
from typing import Callable

from .store import TraceStore


@dataclass
class CheckResult:
    name: str
    score: float  # 0.0 to 1.0
    issues: list[str] = field(default_factory=list)
    details: str = ""


# Type for a check function: takes (trace_dict) -> CheckResult
Check = Callable[[dict], CheckResult]


# --- Built-in rule-based checks ---

def check_completion(trace: dict) -> CheckResult:
    run = trace["run"]
    if run["status"] != "completed":
        return CheckResult("completion", 0.0, [f"Run failed with status: {run['status']}"])
    return CheckResult("completion", 1.0)


def check_tool_errors(trace: dict) -> CheckResult:
    errors = [e for e in trace["events"] if e["event_type"] == "tool_error"]
    if not errors:
        return CheckResult("tool_errors", 1.0)
    issues = [f"Tool '{e['data']['tool']}' errored: {e['data']['error']}" for e in errors]
    score = max(0.0, 1.0 - len(errors) * 0.3)
    return CheckResult("tool_errors", score, issues)


def check_output(trace: dict) -> CheckResult:
    outputs = [e for e in trace["events"] if e["event_type"] == "output"]
    if not outputs:
        return CheckResult("output", 0.0, ["No output produced"])
    if all(not e["data"].get("content") for e in outputs):
        return CheckResult("output", 0.5, ["Output was empty"])
    return CheckResult("output", 1.0)


def check_latency(trace: dict, threshold_ms: float = 5000) -> CheckResult:
    slow = [
        e for e in trace["events"]
        if e["event_type"] == "tool_result" and e["data"].get("duration_ms", 0) > threshold_ms
    ]
    if slow:
        tools = [e["data"]["tool"] for e in slow]
        return CheckResult("latency", 0.7, [f"Slow tool calls (>{threshold_ms}ms): {', '.join(tools)}"])
    return CheckResult("latency", 1.0)


DEFAULT_CHECKS: list[Check] = [check_completion, check_tool_errors, check_output, check_latency]


# --- LLM-based checks (require a judge function) ---

def make_hallucination_check(judge: Callable[[str], str]) -> Check:
    """Create a hallucination check that uses an LLM as judge.

    Args:
        judge: A function that takes a prompt string and returns the LLM's response string.
               Works with any LLM — OpenAI, Anthropic, local models, etc.
    """
    def check(trace: dict) -> CheckResult:
        input_text = trace["run"]["input"]
        output_text = trace["run"]["output"] or ""
        tool_results = [
            e["data"] for e in trace["events"] if e["event_type"] == "tool_result"
        ]
        tool_context = "\n".join(
            f"- {t['tool']}: {t['result']}" for t in tool_results
        )

        prompt = f"""You are an evaluation judge. Check if the agent's output contains hallucinations —
claims not supported by the tool results or the input.

USER INPUT: {input_text}

TOOL RESULTS:
{tool_context or '(no tools called)'}

AGENT OUTPUT: {output_text}

Respond in this exact JSON format:
{{"score": <float 0.0 to 1.0 where 1.0 means no hallucination>, "issues": [<list of hallucination issues found>]}}"""

        response = judge(prompt)
        try:
            parsed = json.loads(response)
            return CheckResult(
                "hallucination",
                float(parsed["score"]),
                parsed.get("issues", []),
                details=response,
            )
        except (json.JSONDecodeError, KeyError):
            return CheckResult("hallucination", 0.5, ["Judge response was not valid JSON"], details=response)

    return check


def make_accuracy_check(judge: Callable[[str], str], expected: str) -> Check:
    """Create an accuracy check that uses an LLM to compare output against expected answer.

    Args:
        judge: A function that takes a prompt string and returns the LLM's response string.
        expected: The expected/ground-truth answer to compare against.
    """
    def check(trace: dict) -> CheckResult:
        output_text = trace["run"]["output"] or ""

        prompt = f"""You are an evaluation judge. Compare the agent's output against the expected answer.
Score how accurate the output is.

EXPECTED ANSWER: {expected}

AGENT OUTPUT: {output_text}

Respond in this exact JSON format:
{{"score": <float 0.0 to 1.0 where 1.0 means perfectly accurate>, "issues": [<list of inaccuracies found>]}}"""

        response = judge(prompt)
        try:
            parsed = json.loads(response)
            return CheckResult(
                "accuracy",
                float(parsed["score"]),
                parsed.get("issues", []),
                details=response,
            )
        except (json.JSONDecodeError, KeyError):
            return CheckResult("accuracy", 0.5, ["Judge response was not valid JSON"], details=response)

    return check


class EvalAgent:
    """Evaluates a traced agent run with configurable checks."""

    def __init__(
        self,
        store: TraceStore | None = None,
        checks: list[Check] | None = None,
        weights: dict[str, float] | None = None,
    ):
        """
        Args:
            store: TraceStore instance.
            checks: List of check functions. Defaults to built-in rule-based checks.
            weights: Optional dict mapping check name -> weight for scoring.
                     If not set, all checks are weighted equally.
        """
        self.store = store or TraceStore()
        self.checks = checks if checks is not None else list(DEFAULT_CHECKS)
        self.weights = weights or {}

    def evaluate(self, run_id: str) -> dict:
        trace = self.store.get_full_trace(run_id)
        if not trace:
            raise ValueError(f"No trace found for run_id={run_id}")

        results: list[CheckResult] = []
        for check in self.checks:
            results.append(check(trace))

        # Weighted average score
        total_weight = 0.0
        weighted_sum = 0.0
        for r in results:
            w = self.weights.get(r.name, 1.0)
            weighted_sum += r.score * w
            total_weight += w

        score = round(weighted_sum / total_weight, 2) if total_weight > 0 else 0.0
        all_issues = []
        for r in results:
            all_issues.extend(r.issues)

        reasoning = self._build_reasoning(trace, results, score)
        self.store.save_eval(run_id, score, reasoning, all_issues)

        return {
            "run_id": run_id,
            "score": score,
            "checks": {r.name: {"score": r.score, "issues": r.issues} for r in results},
            "issues": all_issues,
            "reasoning": reasoning,
        }

    def _build_reasoning(self, trace: dict, results: list[CheckResult], score: float) -> str:
        run = trace["run"]
        events = trace["events"]
        tool_calls = [e for e in events if e["event_type"] == "tool_call"]

        lines = [
            f"Agent: {run['agent_name']}",
            f"Status: {run['status']}",
            f"Total events: {len(events)}",
            f"Overall score: {score}",
            "",
            "Check results:",
        ]
        for r in results:
            w = self.weights.get(r.name, 1.0)
            lines.append(f"  [{r.name}] score={r.score} weight={w}")
            for issue in r.issues:
                lines.append(f"    - {issue}")
        if tool_calls:
            lines.append("")
            lines.append("Tool call sequence:")
            for tc in tool_calls:
                lines.append(f"  -> {tc['data']['tool']}")
        return "\n".join(lines)

    def debug(self, run_id: str) -> str:
        """Return a human-readable debug dump of the full trace."""
        trace = self.store.get_full_trace(run_id)
        if not trace:
            return f"No trace found for run_id={run_id}"

        lines = [
            f"=== Debug Trace: {run_id} ===",
            f"Agent: {trace['run']['agent_name']}",
            f"Status: {trace['run']['status']}",
            f"Input: {trace['run']['input']}",
            f"Output: {trace['run']['output']}",
            f"Started: {trace['run']['started_at']}",
            f"Finished: {trace['run']['finished_at']}",
            "",
            "--- Events ---",
        ]
        for e in trace["events"]:
            lines.append(f"[{e['timestamp']}] {e['event_type']}: {json.dumps(e['data'], indent=2)}")

        eval_result = self.store.get_eval(run_id)
        if eval_result:
            lines.extend([
                "",
                "--- Evaluation ---",
                f"Score: {eval_result['score']}",
                f"Issues: {eval_result['issues']}",
                f"Reasoning:\n{eval_result['reasoning']}",
            ])

        return "\n".join(lines)
