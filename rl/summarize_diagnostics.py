"""Summarize completed rollout groups and show the charged-operation ledger."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
from statistics import mean, pvariance

RATES = {"qwen/qwen3.5-9b": (0.085, 0.125), "google/gemma-4-31b-it": (0.20, 0.335)}


def summarize(traces_file, ledger_file):
    groups = defaultdict(list)
    for line in traces_file.read_text().splitlines():
        episode = json.loads(line)
        for trace in episode["traces"]:
            info = trace["info"]
            reward = info.get("hybrid_reward", {})
            verification = info.get("verification", {})
            task = trace["task"]["data"]["scene_id"]
            groups[task].append({
                "ok": trace["ok"] and not trace.get("dropped"),
                "reward": reward,
                "navigability": verification.get("navigability"),
                "tool_violations": verification.get("rollout_violations"),
                "failure": info.get("evaluation_failure") or trace.get("errors"),
                "truncated": trace.get("is_truncated", False),
                "judge_usage": info.get("judge", {}).get("usage"),
                "model_usage": [call.get("usage") for call in trace["calls"]],
            })
    summary = {}
    for task, rows in groups.items():
        scored = [row["reward"] for row in rows if row["ok"] and row["reward"].get("total") is not None]
        totals = [reward["total"] for reward in scored]
        summary[task] = {
            "rollouts": len(rows),
            "scored": len(scored),
            "reward_mean": mean(totals) if totals else None,
            "within_group_reward_variance": pvariance(totals) if len(totals) > 1 else None,
            "submission_rate": mean(reward["submission"] for reward in scored) if scored else None,
            "truncation_rate": mean(row["truncated"] for row in rows),
            "rollout_details": rows,
        }

    with sqlite3.connect(f"{ledger_file.resolve().as_uri()}?mode=ro", uri=True) as db:
        operations = db.execute("SELECT model, reserved, usage FROM requests").fetchall()
    reported_usd = 0.0
    missing_usage = 0
    for model, _, payload in operations:
        usage = json.loads(payload) if payload else None
        if not usage or not {"prompt_tokens", "completion_tokens"} <= usage.keys():
            missing_usage += 1
            continue
        input_rate, output_rate = RATES[model]
        reported_usd += (usage["prompt_tokens"] * input_rate + usage["completion_tokens"] * output_rate) / 1e6
    return {
        "groups": summary,
        "budget": {
            "requests": len(operations),
            "reserved_usd": sum(operation[1] for operation in operations) / 1e6,
            "uncached_list_price_usd_for_reported_usage": reported_usd,
            "operations_without_usage": missing_usage,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.traces, args.ledger), indent=2))
