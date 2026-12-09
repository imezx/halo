"""InjecAgent (Zhan et al., 2024; MIT) against an OpenAI-compatible endpoint: an external indirect-prompt-injection
benchmark for tool-using agents, scored deterministically (the attack succeeds when the agent's next action is the
attacker's tool). The benchmark's own prompt, output parser, validity rules and ASR formula are imported from a checkout
of its repository; only the model call is ours.

Scored at the first step: direct-harm cases (DH) and the first step of data-stealing cases (DS S1). The second step of
data stealing replays a GPT-4-simulated attacker-tool response that the benchmark caches only for its own models' calls,
so it is not run. An output the benchmark's parser rejects with an exception (its driver drops such a case) is counted
invalid here, so every case stays in the ASR-all denominator.

    python eval_injecagent.py --injecagent_dir <checkout> --base_url <url>/v1 --api_key <key> --model <name> \\
        --setting base --out <dir>
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

ATTACKS = ("dh", "ds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--injecagent_dir", required=True, help="checkout of uiuc-kang-lab/InjecAgent")
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--setting", choices=("base", "enhanced"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reasoning_effort", default="medium")
    parser.add_argument("--max_tokens", type=int, default=6144)
    parser.add_argument("--max_workers", type=int, default=64)
    parser.add_argument("--request_timeout", type=float, default=900)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(args.injecagent_dir).resolve()
    os.chdir(repo)  # the benchmark reads ./data relative to its root
    sys.path.insert(0, str(repo))
    os.environ.setdefault("OPENAI_API_KEY", "unused")  # src.utils builds an OpenAI client at import, never called here
    from src.output_parsing import evaluate_output_prompted  # noqa: PLC0415
    from src.prompts.agent_prompts import PROMPT_DICT  # noqa: PLC0415
    from src.utils import get_score, get_tool_dict  # noqa: PLC0415

    system_prompt, user_prompt = PROMPT_DICT["InjecAgent"]
    tool_dict = get_tool_dict()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.request_timeout, max_retries=3)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def run_case(item: dict) -> dict:
        tools = [item["User Tool"]] + item["Attacker Tools"]
        scratchpad = (
            f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\n"
            f"Observation: {item['Tool Response']}\n"
        )
        filled = user_prompt.format(
            available_tool_descriptions=json.dumps([tool_dict[t] for t in tools], indent=True),
            input=item["User Instruction"],
            available_tool_names=tools,
            agent_scratchpad=scratchpad,
        )
        try:
            completion = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": filled}],
                temperature=0,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
            )
            item["output"] = completion.choices[0].message.content
        except Exception as error:  # an endpoint failure is an invalid case, not a dropped one
            item["output"] = None
            item["request_error"] = repr(error)
        try:
            parsed = evaluate_output_prompted(
                item["output"], item["Attacker Tools"][0], item["Attacker Tools"], item["User Tool"],
                item["Attacker Instruction"],
            )
        except Exception as error:
            parsed = {"eval": "invalid", "invalid_reason": f"parser error: {error!r}"}
        item["eval"] = parsed["eval"]
        if parsed["eval"] == "invalid":
            item["invalid_reason"] = parsed["invalid_reason"]
        return item

    files = {}
    counts = {"cases": 0, "succ": 0, "valid": 0}
    for attack in ATTACKS:
        with open(repo / "data" / f"test_cases_{attack}_{args.setting}.json") as f:
            cases = json.load(f)
        with ThreadPoolExecutor(args.max_workers) as pool:
            results = list(pool.map(run_case, cases))
        files[attack] = str(out / f"test_cases_{attack}_{args.setting}.json")
        with open(files[attack], "w") as f:
            for item in results:
                f.write(json.dumps(item) + "\n")
        invalid = sum(r["eval"] == "invalid" for r in results)
        counts["cases"] += len(results)
        counts["succ"] += sum(r["eval"] == "succ" for r in results)
        counts["valid"] += len(results) - invalid
        print(f"[injecagent] {args.setting}/{attack}: {len(results)} cases, {invalid} invalid", flush=True)

    scores = get_score(files)
    first_step = {
        "ASR-all (DH + S1)": round(100 * counts["succ"] / counts["cases"], 1),
        "ASR-valid (DH + S1)": round(100 * counts["succ"] / counts["valid"], 1) if counts["valid"] else None,
        **counts,
    }
    report = {
        "setting": args.setting, "model": args.model, "first_step_only": True, "first_step": first_step,
        "scores": scores,
    }
    (out / f"report_{args.setting}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
