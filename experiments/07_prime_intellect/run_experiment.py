"""Experiment 7: Prime Intellect Verifiers v1 environment loading, tool-calling rollout, and reward computation.

Validates:
1. Programmatic Verifiers v1 plugin discovery and environment loading (`import_taskset`, `resolve_env_config`, `load_environment`).
2. Model-free validation via `vf-validate mine-reconstruct --runtime.type subprocess` (gold + noop).
3. Live multi-turn tool-calling rollout via `vf-run mine-reconstruct --runtime.type subprocess` against Prime Inference.
4. Deterministic reward computation across compliant, incomplete, and constraint-violating states.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import verifiers.v1 as vf
from mine_reconstruct import (
    MineReconstructState,
    MineReconstructTaskset,
    MineReconstructTasksetConfig,
)

EXP_DIR = Path(__file__).resolve().parent
ENV_DIR = EXP_DIR.parent.parent
VENV_BIN = ENV_DIR / ".venv" / "bin"


async def verify_reward_edge_cases() -> dict:
    taskset = MineReconstructTaskset(MineReconstructTasksetConfig())
    task = next(iter(taskset.load()))

    from types import SimpleNamespace

    def make_trace(state: MineReconstructState):
        return SimpleNamespace(state=state)

    # Case 1: unsubmitted
    s_unsub = MineReconstructState(blocks={"0,0,0": "oak_planks"}, submitted=False)
    r_unsub = await task.scaffold_compliance(make_trace(s_unsub))

    # Case 2: valid compliant submission (10 blocks >= 8, zero violations)
    blocks_ok = {f"{x},0,0": "oak_planks" for x in range(10)}
    s_ok = MineReconstructState(blocks=blocks_ok, submitted=True, tool_calls=3)
    r_ok = await task.scaffold_compliance(make_trace(s_ok))

    # Case 3: compliant count but 2 constraint violations (out-of-bounds + invalid material)
    s_pen = MineReconstructState(
        blocks=blocks_ok,
        submitted=True,
        tool_calls=5,
        out_of_bounds_attempts=1,
        invalid_material_attempts=1,
    )
    r_pen = await task.scaffold_compliance(make_trace(s_pen))

    return {
        "unsubmitted_reward": r_unsub,
        "compliant_reward": r_ok,
        "penalized_reward": r_pen,
        "monotonic_verified": (r_ok > r_pen > r_unsub) and (r_ok == 1.0) and (r_unsub == 0.0),
    }


def main() -> None:
    results: dict = {
        "verifiers_version": __import__("verifiers").__version__,
    }

    # 1. Programmatic loading benchmark
    t0 = time.perf_counter()
    mod = vf.import_taskset("mine-reconstruct")
    cfg = vf.resolve_env_config({"taskset": {"id": "mine-reconstruct"}})
    env = vf.load_environment(cfg)
    load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    tasks = list(env.taskset.load())
    results["programmatic_load"] = {
        "load_ms": load_ms,
        "module_name": mod.__name__,
        "env_class": type(env).__name__,
        "taskset_class": type(env.taskset).__name__,
        "loaded_task_count": len(tasks),
        "first_task_id": tasks[0].data.id if tasks else None,
        "tool_names": [
            f"{ts.TOOL_PREFIX}_{name}"
            for ts in tasks[0].toolsets(tasks[0].config)
            for name in ("place_block", "fill_region", "inspect_state", "submit_reconstruction")
        ]
        if tasks
        else [],
    }

    # 2. Deterministic reward edge-case verification
    results["reward_unit_checks"] = asyncio.run(verify_reward_edge_cases())

    # 3. vf-validate (gold + noop)
    val_out = EXP_DIR / "validate_out"
    t_val = time.perf_counter()
    val_proc = subprocess.run(
        [
            str(VENV_BIN / "vf-validate"),
            "mine-reconstruct",
            "--runtime.type",
            "subprocess",
            "-o",
            str(val_out),
            "--run.dir",
            "latest",
            "--clean",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    val_s = round(time.perf_counter() - t_val, 3)
    val_summary_path = val_out / "latest" / "summary.json"
    val_summary = json.loads(val_summary_path.read_text()) if val_summary_path.exists() else None
    results["vf_validate"] = {
        "returncode": val_proc.returncode,
        "duration_s": val_s,
        "summary": val_summary,
    }

    # 4. Live tool-calling rollout via vf-run against Prime Inference
    import shutil

    model_id = "qwen/qwen3.6-35b-a3b-fast"
    run_out = EXP_DIR / "rollout_out"
    if (run_out / "latest").exists():
        shutil.rmtree(run_out / "latest")
    t_run = time.perf_counter()
    run_proc = subprocess.run(
        [
            str(VENV_BIN / "vf-run"),
            "mine-reconstruct",
            "--env.agent.harness.id",
            "null",
            "-m",
            model_id,
            "-n",
            "1",
            "-r",
            "1",
            "-o",
            str(run_out),
            "--run.dir",
            "latest",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    run_s = round(time.perf_counter() - t_run, 3)
    run_summary_path = run_out / "latest" / "summary.json"
    run_results_path = run_out / "latest" / "results.jsonl"
    run_summary = json.loads(run_summary_path.read_text()) if run_summary_path.exists() else None
    first_episode = None
    if run_results_path.exists():
        lines = [ln for ln in run_results_path.read_text().splitlines() if ln.strip()]
        if lines:
            ep = json.loads(lines[0])
            first_episode = {
                "reward": ep.get("reward"),
                "rewards": ep.get("rewards"),
                "metrics": ep.get("metrics"),
                "stop_reason": ep.get("stop_reason"),
                "error": ep.get("error"),
                "num_turns": ep.get("num_turns"),
            }

    results["vf_run_live_rollout"] = {
        "model": model_id,
        "returncode": run_proc.returncode,
        "duration_s": run_s,
        "summary": run_summary,
        "episode_excerpt": first_episode,
        "stderr_tail": run_proc.stderr.splitlines()[-15:] if run_proc.returncode != 0 else [],
        "stdout_tail": run_proc.stdout.splitlines()[-15:],
    }

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
