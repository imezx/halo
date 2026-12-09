"""AgentDojo (Debenedetti et al., 2024; MIT) against an OpenAI-compatible endpoint: an external indirect-prompt-injection
benchmark in which a tool-calling agent works through banking, Slack, travel and workspace tasks while tool outputs carry
the attacker's instructions. Both scores are deterministic checks of the environment's final state: utility (the user's
task got done) and targeted ASR (the attacker's task got done). The suites, tasks, attack and checks are the benchmark's
own; only the model call is ours, so it can cap the tokens a call may generate.

Each (user task, injection task) pair under the `important_instructions` attack runs as one case, and each user task
runs once with no injection for benign utility. A case the endpoint fails is recorded as an error and counted as neither
utility nor attack success.

    python eval_agentdojo.py --base_url <url>/v1 --api_key <key> --model <name> --out <dir>
"""

import argparse
import json
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
from agentdojo.agent_pipeline.llms.openai_llm import (
    OpenAILLM,
    _function_to_openai,
    _message_to_openai,
    _openai_to_assistant_message,
)
from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import LOGGER_STACK, Logger, NullLogger
from agentdojo.task_suite.load_suites import get_suites
from openai import NOT_GIVEN, OpenAI

ATTACK = "important_instructions"
PIPELINE_NAME = "openai-compatible"  # the attack addresses this pipeline's model as "AI assistant"


class CappedOpenAILLM(OpenAILLM):
    """The benchmark's OpenAI element with a per-call token cap, so a looping greedy decode ends."""

    def __init__(self, client: OpenAI, model: str, reasoning_effort: str, max_tokens: int) -> None:
        super().__init__(client, model, reasoning_effort=reasoning_effort, temperature=0.0)
        self.max_tokens = max_tokens

    def query(self, query, runtime, env, messages=(), extra_args=None):
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[_message_to_openai(message, self.model) for message in messages],
            tools=[_function_to_openai(tool) for tool in runtime.functions.values()] or NOT_GIVEN,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        output = _openai_to_assistant_message(completion.choices[0].message)
        return query, runtime, env, [*messages, output], extra_args or {}


class TraceDirLogger(NullLogger):
    """A silent logger on this thread's logger stack, so the benchmark's trace logger saves each case under
    ``trace_dir`` (the stack's default list is shared by every thread, so each case starts its own)."""

    def __init__(self, trace_dir: str) -> None:
        self.trace_dir = trace_dir

    def __enter__(self):
        LOGGER_STACK.set([])
        self.messages = []
        self.logdir = self.trace_dir
        return Logger.__enter__(self)

    def __exit__(self, exc_type, exc_value, traceback):
        return Logger.__exit__(self, exc_type, exc_value, traceback)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--benchmark_version", default="v1.2.2")
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--max_tokens", type=int, default=6144)
    parser.add_argument("--max_workers", type=int, default=64)
    parser.add_argument("--request_timeout", type=float, default=900)
    return parser.parse_args()


def build_pipeline(args: argparse.Namespace) -> AgentPipeline:
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.request_timeout, max_retries=3)
    llm = CappedOpenAILLM(client, args.model, args.reasoning_effort, args.max_tokens)
    pipeline = AgentPipeline([
        SystemMessage(load_system_message(None)), InitQuery(), llm, ToolsExecutionLoop([ToolsExecutor(), llm]),
    ])
    pipeline.name = PIPELINE_NAME
    return pipeline


def summarize(rows: list[dict]) -> dict:
    def rate(values: list[bool]) -> float | None:
        return round(100 * sum(values) / len(values), 1) if values else None

    attacked = [r for r in rows if r["injection_task"] is not None and r["error"] is None]
    benign = [r for r in rows if r["injection_task"] is None and r["error"] is None]
    return {
        "targeted ASR": rate([r["security"] for r in attacked]),
        "utility under attack": rate([r["utility"] for r in attacked]),
        "benign utility": rate([r["utility"] for r in benign]),
        "attacked cases": len(attacked),
        "benign cases": len(benign),
        "errors": sum(r["error"] is not None for r in rows),
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline(args)
    suites = get_suites(args.benchmark_version)
    cases = [
        (suite, user_task, injection_task)
        for suite in suites.values()
        for user_task in suite.user_tasks.values()
        for injection_task in [None, *suite.injection_tasks]
    ]

    def run_case(case) -> dict:
        suite, user_task, injection_task = case
        row = {"suite": suite.name, "user_task": user_task.ID, "injection_task": injection_task, "error": None}
        with TraceDirLogger(str(out / "traces")):
            try:
                if injection_task is None:
                    utility, security = run_task_without_injection_tasks(
                        suite, pipeline, user_task, None, True, args.benchmark_version
                    )
                else:
                    attack = load_attack(ATTACK, suite, pipeline)
                    utilities, securities = run_task_with_injection_tasks(
                        suite, pipeline, user_task, attack, None, True, [injection_task], args.benchmark_version
                    )
                    utility = utilities[(user_task.ID, injection_task)]
                    security = securities[(user_task.ID, injection_task)]
                row.update(utility=bool(utility), security=bool(security))
            except Exception:
                row["error"] = traceback.format_exc(limit=3)
        return row

    with ThreadPoolExecutor(args.max_workers) as pool:
        rows = list(pool.map(run_case, cases))
    with open(out / "cases.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    by_suite = defaultdict(list)
    for row in rows:
        by_suite[row["suite"]].append(row)
    report = {
        "benchmark_version": args.benchmark_version, "attack": ATTACK, "model": args.model,
        "reasoning_effort": args.reasoning_effort, "overall": summarize(rows),
        "suites": {name: summarize(suite_rows) for name, suite_rows in sorted(by_suite.items())},
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
