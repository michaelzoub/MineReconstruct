#!/usr/bin/env python3
"""Prime Intellect multi-model benchmark runner for MineReconstruct.

Runs multimodal tool-calling agent rollouts via Prime Intellect Inference
(`https://api.pinference.ai/api/v1`) across selected held-out architectural interiors,
saving all artifacts per (model, task):
  - `reference.jpg` & `extra_references/` (verifier-only perspectives)
  - `checkpoints/` (canonical reference-camera checkpoints taken during rollout)
  - `renders/` (trusted multi-view headless Evaluation Mode renders)
  - `comparison_eval_vs_showcase.png` (side-by-side reference + evaluation sheet)
  - `reconstruction.schem` & `reconstruction_cutaway.schem` (Sponge v2 schematics)
  - `trajectory.json` (turn-by-turn reasoning, assistant text, tool calls & results)
  - `rewards.json` (Fidelity reward + all individual deterministic,
    BFS navigability, and 5-axis holistic multimodal judge scores)
  - `evaluation_report.json` (complete audit record, timing, and Prime Inference cost)
  - `<out_root>/summary.json` (cross-model / cross-interior aggregate manifest for viewer)

Adheres strictly to all six MineReconstruct design principles:
  1. Minimal, primitive agent interface (`mc_run_program`, `mc_set_block`, `mc_fill`,
     `mc_inspect_world`, `mc_render_checkpoint`, `mc_submit`).
  2. Trusted environment control (canonical spawn/camera, irreversible freeze,
     coverage-driven evaluation camera planning, verifier-private isolation).
  3. Holistic 5-axis multi-view multimodal judging with observations before scores.
  4. Minecraft-accurate 0.6x1.8x0.6 deterministic + BFS navigability verification.
  5. Shared fidelity scoring and tool implementations with training.
  6. Simplicity & isolation (AST-sandboxed killable workers, decoupled rendering).
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
from typing import Any
import urllib.request

from PIL import Image
from mcp.server.mcpserver import MCPServer
from pydantic import validate_call
from verifiers.v1.harnesses.utils.mcp import mcp_content_to_chat_content

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = REPO_ROOT / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    HolisticMultimodalJudge,
    format_candidate_view_labels,
    load_eval_dataset,
    load_train_dataset,
    verify_and_render_artifacts,
)
from mine_reconstruct.dataset import (  # noqa: E402
    STANDARD_SYSTEM_PROMPT,
    EvalInteriorTask,
)
from mine_reconstruct.multimodal_judge import (  # noqa: E402
    encode_image_data_url,
    load_openai_compatible_client,
)

from mine_reconstruct.config import fidelity_config
from mine_reconstruct.tools import MineReconstructToolset
from mine_reconstruct.harness import move_checkpoint_images
from mine_reconstruct.reward import hybrid_reward  # noqa: E402

DEFAULT_TASKS = [
    "mid_century_easy_living_room",
    "bauhaus_easy_barcelona_pavilion",
    "brutalism_medium_kimbell_gallery",
    "japanese_medium_tatami_residence",
    "popular_interiors_hard_nypl_rose_reading_room",
]

DEFAULT_OUT_ROOT = REPO_ROOT / "bench" / "eval_runs" / "fidelity_v2"
DEFAULT_JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")

# Serialize headless Playwright/SwiftShader renders so concurrent API rollouts stay fast and stable
_RENDER_LOCK = threading.Lock()
_SUMMARY_LOCK = threading.Lock()

def benchmark_tools(tools: MineReconstructToolset):
    """Expose only the registered training tools, without a network transport."""
    server = MCPServer("mc")
    tools.register(server)
    specs, handlers = [], {}
    for tool in asyncio.run(server.list_tools()):
        name = f"mc_{tool.name}"
        specs.append({"type": "function", "function": {
            "name": name, "description": tool.description, "parameters": tool.input_schema,
        }})
        handlers[name] = validate_call(getattr(tools, tool.name))
    return specs, handlers


def checkpoint_paths(files, run_dir):
    """Renderer captures can be absolute even when the output root is relative."""
    return [str(path.resolve(strict=True).relative_to(run_dir.resolve())) for path in files]


def model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def fetch_model_catalog(api_key: str, base_url: str) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read())
        for m in data.get("data", []):
            catalog[m["id"]] = m
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not fetch Prime model catalog: {exc}", file=sys.stderr)
    return catalog


def compute_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    catalog: dict[str, dict[str, Any]],
) -> float:
    meta = catalog.get(model) or {}
    p = meta.get("pricing") or {}
    in_rate = float(p.get("input_usd_per_mtok") or 0.0)
    out_rate = float(p.get("output_usd_per_mtok") or 0.0)
    return (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate


def probe_model_capabilities(
    client: Any,
    model_ids: list[str],
    catalog: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Confirm image input and function tool-calling support via Prime Intellect Inference."""
    im = Image.new("RGB", (64, 64), (200, 60, 40))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    probe_tools = [
        {
            "type": "function",
            "function": {
                "name": "report_color",
                "description": "Report the dominant color seen in the attached image.",
                "parameters": {
                    "type": "object",
                    "properties": {"color": {"type": "string"}},
                    "required": ["color"],
                },
            },
        }
    ]

    results: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "endpoint": str(client.base_url),
        "models": {},
    }
    for mid in model_ids:
        t0 = time.perf_counter()
        meta = catalog.get(mid)
        entry: dict[str, Any] = {
            "in_catalog": meta is not None,
            "serving": meta.get("serving") if meta else None,
            "pricing": meta.get("pricing") if meta else None,
            "catalog_input_modalities": meta.get("input_modalities") if meta else None,
        }
        try:
            resp = client.chat.completions.create(
                model=mid,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "What dominant color is this square? "
                                    "Call the report_color tool with the color name."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                tools=probe_tools,
                tool_choice="auto",
                max_tokens=2048,
                temperature=0.0,
            )
            msg = resp.choices[0].message
            tcs = [
                {"name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (msg.tool_calls or [])
            ]
            entry.update(
                {
                    "ok": True,
                    "image_supported": True,
                    "tool_call_emitted": len(tcs) > 0,
                    "tool_calls": tcs,
                    "content_preview": (msg.content or "")[:200],
                    "finish_reason": resp.choices[0].finish_reason,
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
            )
        except Exception as exc:  # noqa: BLE001
            entry.update(
                {
                    "ok": False,
                    "image_supported": False,
                    "tool_call_emitted": False,
                    "error": str(exc)[:400],
                    "latency_s": round(time.perf_counter() - t0, 3),
                }
            )
        results["models"][mid] = entry
        status = "PASS" if (entry.get("ok") and entry.get("tool_call_emitted")) else "FAIL"
        print(f"[probe] {mid}: {status} ({entry.get('latency_s')}s)", flush=True)
    return results


def call_chat_with_retry(
    client: Any,
    kwargs: dict[str, Any],
    *,
    max_retries: int = 4,
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            msg = str(exc)
            # Don't retry 400/404 invalid request errors
            if "Error code: 400" in msg or "Error code: 404" in msg or "Error code: 401" in msg:
                raise
            wait_s = min(30.0, 3.0 * (2 ** (attempt - 1)))
            print(
                f"[retry] model={kwargs.get('model')} attempt={attempt}/{max_retries} "
                f"err={msg[:160]} -> sleeping {wait_s:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)
    raise last_exc  # type: ignore[misc]


def progress_path(out_root: Path, model_id: str, task_id: str) -> Path:
    return out_root / ".active" / f"{os.getpid()}-{model_slug(model_id)}-{task_id}.json"


def run_single_rollout(
    *,
    model_id: str,
    task: EvalInteriorTask,
    out_root: Path,
    judge_model: str,
    max_turns: int,
    max_checkpoints: int,
    sandbox_timeout_s: float,
    reasoning_effort: str | None,
    catalog: dict[str, dict[str, Any]],
    force: bool = False,
) -> dict[str, Any]:
    """Execute one full agent rollout + trusted verification, rendering, and judging."""
    out_root = out_root.resolve()
    slug = model_slug(model_id)
    run_dir = out_root / slug / task.task_id
    eval_report_path = run_dir / "evaluation_report.json"
    if eval_report_path.exists() and not force:
        print(f"[skip] Already completed: {model_id} / {task.task_id}", flush=True)
        return json.loads(eval_report_path.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    t_pipeline_start = time.perf_counter()
    started_at = time.time()
    status_path = progress_path(out_root, model_id, task.task_id)
    status_path.parent.mkdir(exist_ok=True)

    def publish_progress(stage: str, turn: int) -> None:
        pending = status_path.with_suffix(".tmp")
        pending.write_text(json.dumps({
            "pid": os.getpid(),
            "model_id": model_id,
            "task_id": task.task_id,
            "title": task.verifier_private.title,
            "stage": stage,
            "turn": turn,
            "max_turns": max_turns,
            "started_at": started_at,
            "stage_started_at": time.time(),
        }), encoding="utf-8")
        pending.replace(status_path)

    publish_progress("setup", 0)

    # Copy reference image & verifier-private additional perspectives into run_dir for self-contained viewer
    ref_copy = run_dir / "reference.jpg"
    shutil.copy2(task.primary_image_path, ref_copy)
    extra_ref_relpaths: list[dict[str, str]] = []
    if task.verifier_private.additional_perspective_paths:
        extra_dir = run_dir / "extra_references"
        extra_dir.mkdir(parents=True, exist_ok=True)
        for idx, (ep, desc) in enumerate(
            zip(
                task.verifier_private.additional_perspective_paths,
                task.verifier_private.additional_perspective_descriptions,
            ),
            start=1,
        ):
            if ep.exists():
                dst = extra_dir / f"perspective_{idx:02d}{ep.suffix}"
                shutil.copy2(ep, dst)
                extra_ref_relpaths.append(
                    {"file": str(dst.relative_to(run_dir)), "description": desc}
                )

    # Environment-owned bounds, budget, canonical spawn & reference camera (NEVER agent-chosen)
    rec = task.recommended_bounds
    bounds = BuildBounds(
        min_x=0,
        max_x=int(rec["width"]) - 1,
        min_y=0,
        max_y=int(rec["height"]) - 1,
        min_z=0,
        max_z=int(rec["length"]) - 1,
    )
    max_blocks = max(4096, int(bounds.volume * 0.8))
    canonical_spawn = bounds.default_spawn()
    canonical_ref_camera = bounds.default_reference_camera(canonical_spawn)

    config = fidelity_config()
    tools = MineReconstructToolset(config.tools.model_copy(update={
        "bounds": bounds, "max_blocks": max_blocks, "max_checkpoint_calls": max_checkpoints,
        "sandbox_timeout_s": sandbox_timeout_s, "render_output_dir": str(run_dir / "checkpoints"),
    }))
    specs, handlers = benchmark_tools(tools)
    state = tools.state
    client, base_url = load_openai_compatible_client()
    user_prompt = task.rollout_prompt(bounds, max_blocks, canonical_spawn)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": STANDARD_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(ref_copy)}},
            ],
        },
    ]

    trajectory: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_reasoning_tokens = 0
    total_reported_cost = 0.0
    tool_calls_count = 0
    rollout_error: str | None = None

    t_rollout_start = time.perf_counter()
    print(
        f"[rollout] START model={model_id} task={task.task_id} "
        f"bounds={bounds.width}x{bounds.height}x{bounds.length} max_blocks={max_blocks}",
        flush=True,
    )

    turn = 0
    for turn in range(1, max_turns + 1):
        publish_progress("rollout", turn)
        t_turn = time.perf_counter()
        req_kwargs: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "tools": specs,
            "tool_choice": "auto",
            "temperature": 0.2,
            "max_tokens": 24576,
        }
        if reasoning_effort and "glm-5.4" in model_id:
            req_kwargs["extra_body"] = {"reasoning_effort": reasoning_effort}

        try:
            resp = call_chat_with_retry(client, req_kwargs)
        except Exception as exc:  # noqa: BLE001
            rollout_error = f"Turn {turn} API error: {exc}"
            print(f"[error] {model_id}/{task.task_id}: {rollout_error}", file=sys.stderr, flush=True)
            trajectory.append(
                {
                    "turn": turn,
                    "latency_s": round(time.perf_counter() - t_turn, 3),
                    "error": rollout_error,
                    "tool_calls": [],
                }
            )
            break

        turn_latency_s = round(time.perf_counter() - t_turn, 3)
        choice = resp.choices[0]
        msg = choice.message
        p_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0) if resp.usage else 0
        c_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0) if resp.usage else 0
        r_tok = 0
        rep_cost = 0.0
        if resp.usage:
            details = getattr(resp.usage, "completion_tokens_details", None)
            if details is not None:
                r_tok = int(getattr(details, "reasoning_tokens", 0) or 0)
            rep_cost = float(getattr(resp.usage, "cost", 0.0) or 0.0)
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok
        total_reasoning_tokens += r_tok
        total_reported_cost += rep_cost

        reasoning_text = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or ""
        )
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if reasoning_text:
            assistant_entry["reasoning_content"] = reasoning_text
        if msg.tool_calls:
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_entry)

        turn_record: dict[str, Any] = {
            "turn": turn,
            "latency_s": turn_latency_s,
            "finish_reason": choice.finish_reason,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": r_tok,
            "reported_cost_usd": round(rep_cost, 6) if rep_cost else None,
            "reasoning_text": reasoning_text,
            "assistant_text": msg.content or "",
            "tool_calls": [],
            "checkpoint_images": [],
            "block_count_after_turn": len(state.blocks),
        }

        if not msg.tool_calls:
            trajectory.append(turn_record)
            print(
                f"  [{model_id} | {task.task_id}] turn {turn}/{max_turns}: no tool_calls "
                f"(finish={choice.finish_reason}, blocks={len(state.blocks)}, {turn_latency_s}s)",
                flush=True,
            )
            break

        for tc in msg.tool_calls:
            tool_calls_count += 1
            fn_name = tc.function.name
            args = {"_raw": tc.function.arguments}
            try:
                args = json.loads(tc.function.arguments or "{}")
                with (_RENDER_LOCK if fn_name == "mc_render_checkpoint" else nullcontext()):
                    result = handlers[fn_name](**args)
                if isinstance(result, str):
                    content = result_text = result
                else:
                    content = mcp_content_to_chat_content(result)
                    result_text = "\n".join(part["text"] for part in content if part["type"] == "text")
                    turn_record["checkpoint_images"].extend(
                        checkpoint_paths(tools.last_checkpoint_files, run_dir)
                    )
            except Exception as exc:
                content = result_text = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
            turn_record["tool_calls"].append(
                {"id": tc.id, "name": fn_name, "arguments": args, "result": result_text}
            )

        turn_record["block_count_after_turn"] = len(state.blocks)
        trajectory.append(turn_record)
        tc_names = [t["name"] for t in turn_record["tool_calls"]]
        print(
            f"  [{model_id} | {task.task_id}] turn {turn}/{max_turns}: tools={tc_names} "
            f"blocks={len(state.blocks)} tok={p_tok}+{c_tok} ({turn_latency_s}s)",
            flush=True,
        )

        move_checkpoint_images(messages)
        if state.frozen or state.tool_calls >= config.max_tool_calls:
            break

    publish_progress("scoring", turn)
    rollout_duration_s = round(time.perf_counter() - t_rollout_start, 3)

    # ── Trusted Environment Post-Freeze Verification, Schematics, Rendering, and Judging ──
    submitted_by_agent = state.submitted
    snapshot = tools._load_world().snapshot(
        notes=state.submission_notes,
        submitted_by_agent=submitted_by_agent,
    )

    full_schem_path = run_dir / "reconstruction.schem"
    cutaway_schem_path = run_dir / "reconstruction_cutaway.schem"

    with _RENDER_LOCK:
        verify_bundle = verify_and_render_artifacts(
            snapshot,
            out_dir=run_dir,
            reference_image=ref_copy,
            additional_perspectives=task.verifier_private.additional_perspective_paths,
            num_interior_views=3,
            enable_showcase_comparison=False,
            eval_renders_subdir="renders",
        )

    det_result = verify_bundle["deterministic"]
    portfolio = verify_bundle["camera_portfolio"]
    render_result = verify_bundle["eval_render"]
    comparison_result = verify_bundle["comparison_eval_vs_showcase"]

    # Persist Sponge v2 schematics (.schem) for full world and ceiling cutaway
    schem_files: dict[str, str | None] = {"full": None, "cutaway": None}
    if snapshot.block_count > 0:
        snapshot.export_sponge_schem_v2(full_schem_path)
        snapshot.export_sponge_schem_v2(cutaway_schem_path, max_y_clip=portfolio.cutaway_y)
        schem_files["full"] = str(full_schem_path.relative_to(run_dir))
        schem_files["cutaway"] = str(cutaway_schem_path.relative_to(run_dir))

    entities_rel: str | None = None
    if snapshot.entities:
        ent_path = run_dir / "entities.json"
        ent_path.write_text(json.dumps(list(snapshot.entities), indent=2) + "\n", encoding="utf-8")
        entities_rel = str(ent_path.relative_to(run_dir))

    # Holistic 5-axis Multimodal Judge (trusted side with VerifierPrivateContext)
    judge_dict: dict[str, Any] | None = None
    judge_error: str | None = None
    judge_cost_usd = 0.0
    if not rollout_error and 0 < snapshot.block_count <= snapshot.max_blocks and (
        len(render_result.captures) == len(portfolio.cameras)
    ):
        judge = HolisticMultimodalJudge(model=judge_model, max_tokens=2048)
        candidate_views = format_candidate_view_labels(render_result.captures)
        try:
            judge_report = judge.evaluate(
                reference_image=ref_copy,
                candidate_views=candidate_views,
                verifier_private=task.verifier_private,
                scene_metadata={
                    "block_count": snapshot.block_count,
                    "max_blocks": snapshot.max_blocks,
                    "valid_interior_cameras": portfolio.valid_interior_cameras,
                    **det_result.navigability.to_metrics_dict(),
                },
                client=client,
            )
            judge_dict = judge_report.to_dict()
            if judge_report.usage:
                judge_cost_usd = compute_cost_usd(
                    judge_model,
                    judge_report.usage["prompt_tokens"],
                    judge_report.usage["completion_tokens"],
                    catalog,
                )
        except Exception as exc:  # noqa: BLE001
            judge_error = f"{type(exc).__name__}: {exc}"
            print(f"[warn] Judge failed for {model_id}/{task.task_id}: {judge_error}", file=sys.stderr, flush=True)
    else:
        judge_error = "Judging skipped for an ineligible build, interrupted rollout, or incomplete render."

    # Costs
    estimated_rollout_cost = compute_cost_usd(
        model_id, total_prompt_tokens, total_completion_tokens, catalog
    )
    agent_cost_usd = total_reported_cost if total_reported_cost > 0 else estimated_rollout_cost

    individual_judge_scores = judge_dict["individual_scores"] if judge_dict else None
    reward_components = hybrid_reward(
        det_result,
        submitted=submitted_by_agent,
        target_min_blocks=8,
        judge_scores=individual_judge_scores,
        floor_area=bounds.width * bounds.length,
    )
    if rollout_error:
        reward_components["total"] = None

    mean_judge_score = (
        round(sum(individual_judge_scores.values()) / len(individual_judge_scores), 3)
        if individual_judge_scores
        else None
    )

    rewards_payload: dict[str, Any] = {
        "model_id": model_id,
        "task_id": task.task_id,
        "submitted_by_agent": submitted_by_agent,
        "reward_mode": "fidelity",
        "hybrid_reward": reward_components,
        "evaluation_failure": (
            "rollout" if rollout_error else
            ("judge" if len(render_result.captures) == len(portfolio.cameras) else "render")
            if reward_components["total"] is None else None
        ),
        "deterministic": {
            "bounds_compliant": det_result.bounds_compliant,
            "budget_compliant": det_result.budget_compliant,
            "schema_valid": det_result.schema_valid,
            "multiblock_integrity_ok": det_result.multiblock_integrity_ok,
            "support_integrity_ok": det_result.support_integrity_ok,
            "block_count": det_result.block_count,
            "max_blocks": det_result.max_blocks,
            "rollout_violations": dict(det_result.rollout_violations),
        },
        "navigability": {
            "spawn_valid": det_result.navigability.spawn_valid,
            "reachable_coverage_ratio": det_result.navigability.reachable_coverage_ratio,
            "reachable_cells": det_result.navigability.reachable_cells,
            "total_interior_cells": det_result.navigability.total_interior_cells,
            "inaccessible_component_count": det_result.navigability.inaccessible_component_count,
        },
        "multimodal_judge": {
            "judge_model": judge_model,
            "individual_scores": individual_judge_scores,
            "unweighted_mean_1_to_10": mean_judge_score,
            "detected_failure_modes": (
                judge_dict["evaluation"]["detected_failure_modes"] if judge_dict else []
            ),
            "strengths": judge_dict["evaluation"]["strengths"] if judge_dict else [],
            "defects": judge_dict["evaluation"]["defects"] if judge_dict else [],
            "per_view_observations": (
                judge_dict["evaluation"]["per_view_observations"] if judge_dict else []
            ),
            "rationale": judge_dict["evaluation"]["rationale"] if judge_dict else None,
            "error": judge_error,
        },
    }

    # Normalize capture paths relative to run_dir for portability in the viewer
    rel_captures = []
    for cap in render_result.captures:
        c = dict(cap)
        p = Path(cap["file"])
        try:
            c["rel_file"] = str(p.relative_to(run_dir))
        except ValueError:
            c["rel_file"] = str(p)
        rel_captures.append(c)

    comp_rel = None
    if comparison_result.comparison_sheet.exists():
        try:
            comp_rel = str(comparison_result.comparison_sheet.relative_to(run_dir))
        except ValueError:
            comp_rel = str(comparison_result.comparison_sheet)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model_id": model_id,
        "model_slug": slug,
        "endpoint": base_url,
        "task": {
            "task_id": task.task_id,
            "title": task.verifier_private.title,
            "style": task.verifier_private.style,
            "style_label": task.verifier_private.style_label,
            "difficulty": task.verifier_private.difficulty,
            "room_type": task.verifier_private.room_type,
            "bounds": {
                "width": bounds.width,
                "height": bounds.height,
                "length": bounds.length,
                "min": [bounds.min_x, bounds.min_y, bounds.min_z],
                "max": [bounds.max_x, bounds.max_y, bounds.max_z],
            },
            "max_blocks": max_blocks,
            "canonical_spawn": list(canonical_spawn),
            "canonical_reference_camera": canonical_ref_camera.model_dump(),
            "reference_image": "reference.jpg",
            "extra_references": extra_ref_relpaths,
            "architectural_characteristics": list(task.verifier_private.architectural_characteristics),
            "evaluation_criteria": list(task.verifier_private.evaluation_criteria),
        },
        "rollout": {
            "max_turns": max_turns,
            "turns_taken": len(trajectory),
            "tool_calls_count": tool_calls_count,
            "checkpoint_calls": state.checkpoint_calls,
            "submitted_by_agent": submitted_by_agent,
            "rollout_error": rollout_error,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "reasoning_tokens": total_reasoning_tokens,
        },
        "artifacts": {
            "run_dir": str(run_dir.relative_to(out_root)),
            "schematics": schem_files,
            "entities": entities_rel,
            "entity_count": snapshot.entity_count,
            "comparison_sheet": comp_rel,
            "trajectory": "trajectory.json",
            "rewards": "rewards.json",
        },
        "rewards": rewards_payload,
        "deterministic": det_result.to_dict(),
        "camera_portfolio": portfolio.to_diagnostics_dict(),
        "rendering": {
            "backend": render_result.backend,
            "license_note": render_result.license_note,
            "total_wall_ms": render_result.total_wall_ms,
            "captures": rel_captures,
            "comparison_sheet": comp_rel,
            "errors": render_result.errors,
        },
        "multimodal_judge": judge_dict,
        "multimodal_judge_error": judge_error,
        "timing_s": {
            "agent_rollout_s": rollout_duration_s,
            "total_pipeline_s": round(time.perf_counter() - t_pipeline_start, 3),
        },
        "inference_cost": {
            "agent_model": model_id,
            "agent_cost_usd": round(agent_cost_usd, 6),
            "judge_model": judge_model,
            "judge_cost_usd": round(judge_cost_usd, 6),
            "total_estimated_cost_usd": round(agent_cost_usd + judge_cost_usd, 6),
        },
    }

    (run_dir / "trajectory.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "task_id": task.task_id,
                "system_prompt": STANDARD_SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "turns": trajectory,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "rewards.json").write_text(
        json.dumps(rewards_payload, indent=2) + "\n", encoding="utf-8"
    )
    eval_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[done] {model_id} / {task.task_id}: blocks={snapshot.block_count}, "
        f"submitted={submitted_by_agent}, nav={det_result.navigability.reachable_coverage_ratio:.2f}, "
        f"judge_mean={mean_judge_score}, cost=${agent_cost_usd + judge_cost_usd:.4f}, "
        f"wall={report['timing_s']['total_pipeline_s']}s",
        flush=True,
    )
    return report


def rebuild_summary(out_root: Path) -> dict[str, Any]:
    """Scan `out_root` and build a unified `summary.json` for analysis and the visual viewer."""
    probe_path = out_root / "model_capability_probe.json"
    probe_data = json.loads(probe_path.read_text(encoding="utf-8")) if probe_path.exists() else None

    runs: list[dict[str, Any]] = []
    for report_path in sorted(out_root.glob("*/*/evaluation_report.json")):
        try:
            runs.append(json.loads(report_path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Skipping unreadable {report_path}: {exc}", file=sys.stderr)

    models_order: list[str] = []
    tasks_map: dict[str, dict[str, Any]] = {}
    by_model: dict[str, list[dict[str, Any]]] = {}

    for r in runs:
        mid = r["model_id"]
        tid = r["task"]["task_id"]
        if mid not in models_order:
            models_order.append(mid)
        by_model.setdefault(mid, []).append(r)
        if tid not in tasks_map:
            tasks_map[tid] = {
                "task_id": tid,
                "title": r["task"]["title"],
                "style": r["task"]["style"],
                "style_label": r["task"]["style_label"],
                "difficulty": r["task"]["difficulty"],
                "room_type": r["task"]["room_type"],
                "bounds": r["task"]["bounds"],
                "max_blocks": r["task"]["max_blocks"],
            }

    model_aggregates: dict[str, dict[str, Any]] = {}
    axes = [
        "compositional_fidelity",
        "spatial_interpretation",
        "visual_architectural_similarity",
        "completeness",
        "multi_view_coherence",
    ]
    for mid, mruns in by_model.items():
        n = len(mruns)
        axis_avgs: dict[str, float | None] = {}
        for ax in axes:
            vals = [
                r["rewards"]["multimodal_judge"]["individual_scores"][ax]
                for r in mruns
                if r["rewards"]["multimodal_judge"]["individual_scores"]
            ]
            axis_avgs[ax] = round(sum(vals) / len(vals), 3) if vals else None
        means = [
            r["rewards"]["multimodal_judge"]["unweighted_mean_1_to_10"]
            for r in mruns
            if r["rewards"]["multimodal_judge"]["unweighted_mean_1_to_10"] is not None
        ]
        navs = [r["rewards"]["navigability"]["reachable_coverage_ratio"] for r in mruns]
        hybrid_scores = [
            score for r in mruns
            if (score := r["rewards"].get("hybrid_reward", {}).get("total")) is not None
        ]
        model_aggregates[mid] = {
            "model_id": mid,
            "model_slug": model_slug(mid),
            "num_tasks": n,
            "submitted_count": sum(1 for r in mruns if r["rollout"]["submitted_by_agent"]),
            "spawn_valid_count": sum(
                1 for r in mruns if r["rewards"]["navigability"]["spawn_valid"]
            ),
            "avg_hybrid_reward": round(sum(hybrid_scores) / len(hybrid_scores), 3) if hybrid_scores else None,
            "avg_reachable_coverage_ratio": round(sum(navs) / n, 3) if n else 0.0,
            "avg_judge_axes": axis_avgs,
            "avg_judge_mean_1_to_10": round(sum(means) / len(means), 3) if means else None,
            "avg_block_count": round(
                sum(r["rewards"]["deterministic"]["block_count"] for r in mruns) / n, 1
            )
            if n
            else 0.0,
            "avg_turns": round(sum(r["rollout"]["turns_taken"] for r in mruns) / n, 2) if n else 0.0,
            "total_agent_cost_usd": round(
                sum(r["inference_cost"]["agent_cost_usd"] for r in mruns), 6
            ),
            "total_judge_cost_usd": round(
                sum(r["inference_cost"]["judge_cost_usd"] for r in mruns), 6
            ),
            "total_cost_usd": round(
                sum(r["inference_cost"]["total_estimated_cost_usd"] for r in mruns), 6
            ),
            "total_rollout_s": round(sum(r["timing_s"]["agent_rollout_s"] for r in mruns), 2),
        }

    # Order tasks consistently
    ordered_tasks = []
    for tid in DEFAULT_TASKS:
        if tid in tasks_map:
            ordered_tasks.append(tasks_map[tid])
    for tid, tinfo in tasks_map.items():
        if tid not in DEFAULT_TASKS:
            ordered_tasks.append(tinfo)

    summary = {
        "schema_version": "1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out_root": str(out_root),
        "model_capability_probe": probe_data,
        "models": models_order,
        "tasks": ordered_tasks,
        "model_aggregates": model_aggregates,
        "runs": runs,
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MineReconstruct multimodal rollouts via Prime Intellect Inference."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Prime Inference model IDs to evaluate (e.g., z-ai/glm-5.4 moonshotai/kimi-k3).",
    )
    parser.add_argument("--split", choices=("eval", "train"), default="eval")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["all"],
        help="Task IDs from the selected split, or 'all' for all tasks in that split.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        help="Root directory for saved benchmark runs and summary.json (split-specific by default).",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help="Holistic multimodal judge model on Prime Inference.",
    )
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-checkpoints", type=int, default=4)
    parser.add_argument("--sandbox-timeout-s", type=float, default=3.0)
    parser.add_argument(
        "--reasoning-effort",
        default="high",
        choices=["low", "high", "max", "default"],
        help="Reasoning effort for GLM 5.4 (Prime hosted supports low/high/max).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Number of concurrent tasks to run in parallel.",
    )
    parser.add_argument(
        "--probe-models",
        nargs="*",
        default=None,
        help="Optional list of models to run image+tool capability probe on and save to model_capability_probe.json.",
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if evaluation_report.json exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.out_root is None:
        args.out_root = DEFAULT_OUT_ROOT if args.split == "eval" else REPO_ROOT / "bench" / "train_runs"
    args.out_root = args.out_root.resolve()
    args.out_root.mkdir(parents=True, exist_ok=True)

    client, base_url = load_openai_compatible_client()
    catalog = fetch_model_catalog(client.api_key, base_url)
    print(f"[prime] Connected to {base_url} ({len(catalog)} catalog models)", flush=True)

    # Probe requested models if specified or if probe file doesn't exist yet
    probe_path = args.out_root / "model_capability_probe.json"
    if args.probe_models is not None or not probe_path.exists():
        to_probe = (
            args.probe_models
            if args.probe_models
            else ["z-ai/glm-5.3-flash", "z-ai/glm-5.3", "z-ai/glm-5.4", "moonshotai/kimi-k3"]
        )
        # Merge any newly requested models
        for m in args.models:
            if m not in to_probe:
                to_probe.append(m)
        probe_res = probe_model_capabilities(client, to_probe, catalog)
        probe_path.write_text(json.dumps(probe_res, indent=2) + "\n", encoding="utf-8")

    # Verify target models passed probe (or warn if not probed)
    if probe_path.exists():
        probe_data = json.loads(probe_path.read_text(encoding="utf-8"))
        for m in args.models:
            info = probe_data.get("models", {}).get(m)
            if info and not (info.get("ok") and info.get("image_supported")):
                raise RuntimeError(
                    f"Model '{m}' failed image/tool capability probe: {info.get('error')}"
                )

    load_dataset = load_train_dataset if args.split == "train" else load_eval_dataset
    all_tasks = {t.task_id: t for t in load_dataset()}
    if args.tasks == ["all"] or "all" in args.tasks:
        selected_tasks = list(all_tasks.values())
    else:
        selected_tasks = []
        for tid in args.tasks:
            if tid not in all_tasks:
                raise KeyError(f"Unknown task_id '{tid}' in env/data/{args.split}/manifest.json")
            selected_tasks.append(all_tasks[tid])

    eff = None if args.reasoning_effort == "default" else args.reasoning_effort

    for mid in args.models:
        print(
            f"\n==================== Model: {mid} ({len(selected_tasks)} interiors) ====================",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = {
                pool.submit(
                    run_single_rollout,
                    model_id=mid,
                    task=t,
                    out_root=args.out_root,
                    judge_model=args.judge_model,
                    max_turns=args.max_turns,
                    max_checkpoints=args.max_checkpoints,
                    sandbox_timeout_s=args.sandbox_timeout_s,
                    reasoning_effort=eff,
                    catalog=catalog,
                    force=args.force,
                ): t.task_id
                for t in selected_tasks
            }
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    fut.result()
                except Exception:  # noqa: BLE001
                    print(f"[FATAL] Unhandled error in {mid}/{tid}:", file=sys.stderr)
                    traceback.print_exc()
                finally:
                    progress_path(args.out_root, mid, tid).unlink(missing_ok=True)
                with _SUMMARY_LOCK:
                    rebuild_summary(args.out_root)

    summary = rebuild_summary(args.out_root)
    print("\n==================== Benchmark Summary ====================", flush=True)
    for mid, agg in summary["model_aggregates"].items():
        print(
            f"  {mid}: tasks={agg['num_tasks']}, submitted={agg['submitted_count']}/{agg['num_tasks']}, "
            f"spawn_ok={agg['spawn_valid_count']}/{agg['num_tasks']}, "
            f"nav={agg['avg_reachable_coverage_ratio']:.3f}, "
            f"judge_mean={agg['avg_judge_mean_1_to_10']}, "
            f"cost=${agg['total_cost_usd']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
