"""End-to-end MineReconstruct validation rollout harness aligned with core design principles.

Strictly adheres to all six MineReconstruct principles:
1. Minimal, Primitive Agent Interface — ONLY fundamental voxel primitives (`set_block`,
   `fill`, `get_block`) and AST-sandboxed isolated `run_program` (zero `hollow_box` or
   architectural macros).
2. Trusted Environment Control — Environment owns canonical spawn & reference camera,
   irreversible world freeze (`WorldSnapshot`), coverage-driven evaluation camera planning,
   headless rendering, deterministic verification, and multimodal judging.
3. Holistic Multi-View Multimodal Evaluation — 5-axis rubric (`compositional_fidelity`,
   `spatial_interpretation`, `visual_architectural_similarity`, `completeness`,
   `multi_view_coherence`) with `per_view_observations` before scores.
4. Minecraft-Accurate Deterministic Verification — Real 0.6x1.8x0.6 player collision
   geometry, stairs/slabs/doors/carpets/fences, BFS coverage & inaccessible components.
5. Deferred Shared Pipeline — Calls each validated component individually and logs all
   individual metrics without committing to production reward weights or aggregation.
6. Simplicity & Isolation — Isolated killable sandbox workers and decoupled rendering.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_DIR = REPO_ROOT / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    EvaluationSceneRenderer,
    HolisticMultimodalJudge,
    RenderShotSpec,
    VoxelWorld,
    WorldConstraintError,
    WorldFrozenError,
    WorldSnapshot,
    format_candidate_view_labels,
    has_camera_clearance,
    plan_evaluation_cameras,
    run_program_atomic,
    verify_and_render_artifacts,
    verify_deterministic,
)
from mine_reconstruct.multimodal_judge import (  # noqa: E402
    encode_image_data_url,
    load_openai_compatible_client,
)

AGENT_MODEL = os.environ.get("AGENT_MODEL", "anthropic/claude-sonnet-5.5")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")
MAX_TURNS = int(os.environ.get("MAX_TURNS", "8"))


def fetch_model_pricing(api_key: str, base_url: str) -> dict[str, dict[str, float]]:
    pricing: dict[str, dict[str, float]] = {}
    try:
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read())
        for m in data.get("data", []):
            p = m.get("pricing") or {}
            if p.get("input_usd_per_mtok") is not None:
                pricing[m["id"]] = {
                    "input_usd_per_mtok": float(p.get("input_usd_per_mtok") or 0.0),
                    "output_usd_per_mtok": float(p.get("output_usd_per_mtok") or 0.0),
                }
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] Could not fetch model pricing: {exc}", file=sys.stderr)
    return pricing


def compute_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_map: dict[str, dict[str, float]],
) -> float:
    p = pricing_map.get(model)
    if not p:
        return 0.0
    return (
        (prompt_tokens / 1_000_000.0) * p["input_usd_per_mtok"]
        + (completion_tokens / 1_000_000.0) * p["output_usd_per_mtok"]
    )


# Strictly minimal primitive agent toolset (NO hollow_box / architectural macros, NO eval camera control)
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "mc_run_program",
            "description": (
                "Execute an AST-allowlisted Python script defining `def build(world):` inside an isolated, "
                "timeout-killed worker. The `world` facade exposes ONLY fundamental voxel primitives: "
                "`world.set_block(x, y, z, state)`, `world.fill(x1, y1, z1, x2, y2, z2, state)`, "
                "`world.get_block(x, y, z)`, plus read-only metadata (`world.bounds`, `world.spawn`, "
                "`world.max_blocks`, `world.block_count`, `world.allowed_materials`). "
                "Define your own Python helper functions for walls, rooms, furniture, or symmetry. "
                "On any error or timeout, the world rolls back atomically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source code defining `def build(world):`.",
                    },
                    "reset_first": {
                        "type": "boolean",
                        "description": "Clear existing blocks before running `build(world)`. Default false.",
                        "default": False,
                    },
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mc_set_block",
            "description": "Place or clear (`air`) a single Minecraft 1.20.4 block at (x, y, z).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "z": {"type": "integer"},
                    "block_state": {"type": "string"},
                },
                "required": ["x", "y", "z", "block_state"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mc_fill",
            "description": "Fill an axis-aligned box [x1..x2, y1..y2, z1..z2] with a single Minecraft 1.20.4 block state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x1": {"type": "integer"},
                    "y1": {"type": "integer"},
                    "z1": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                    "z2": {"type": "integer"},
                    "block_state": {"type": "string"},
                },
                "required": ["x1", "y1", "z1", "x2", "y2", "z2", "block_state"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mc_inspect_world",
            "description": "Inspect lightweight world summary (bounds, canonical spawn, budget, material counts, optional Y slice).",
            "parameters": {
                "type": "object",
                "properties": {
                    "slice_y": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mc_render_checkpoint",
            "description": (
                "Render the trusted environment's canonical reference-aligned camera pose so you can "
                "verify orientation, framing, and scale against the visual reference before submitting."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mc_submit",
            "description": (
                "Irreversibly freeze the final world state and submit the reconstruction for trusted "
                "multi-view rendering, deterministic verification, and holistic multimodal evaluation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "notes": {"type": "string"},
                },
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = (
    "You are an architectural 3D reconstruction agent. Your goal is to reconstruct the "
    "architectural interior shown in the reference photograph as a complete, explorable, "
    "proportionally accurate 3D Minecraft 1.20.4 interior within the given spatial bounds "
    "and block budget using ONLY fundamental voxel primitives (`mc_run_program`, `mc_set_block`, `mc_fill`).\n\n"
    "- Write your own Python procedural helper functions inside `mc_run_program`.\n"
    "- Ensure the environment's canonical spawn cell has solid floor support and clear 2-block headroom, "
    "and that the entire interior is physically navigable by a 0.6 x 1.8 x 0.6 Minecraft player.\n"
    "- Avoid single-viewpoint facades; finish all walls, floor, ceiling, corners, and inferred rear zones.\n"
    "- Use `mc_render_checkpoint` to verify framing from the environment's canonical reference camera, "
    "then call `mc_submit` to freeze the world for evaluation."
)


def main() -> None:
    run_dir = Path(
        os.environ.get(
            "RUN_DIR",
            str(REPO_ROOT / "bench" / "runs" / "tropical_living_room"),
        )
    )
    ref_image = run_dir / "reference.jpg"
    if not ref_image.exists():
        raise FileNotFoundError(f"Missing reference image: {ref_image}")

    t_pipeline_start = time.perf_counter()

    # Environment-owned bounds, canonical spawn, and canonical reference camera (NEVER agent-chosen)
    bounds = BuildBounds(min_x=0, max_x=23, min_y=0, max_y=11, min_z=0, max_z=23)
    max_blocks = 6500
    canonical_spawn = (11, 1, 20)
    canonical_ref_camera = CameraPose(
        pos=(11.5, 2.62, 20.5),
        look_at=(11.5, 2.5, 2.0),
        fov=72.0,
    )
    world = VoxelWorld(
        bounds=bounds,
        max_blocks=max_blocks,
        spawn=canonical_spawn,
        canonical_reference_camera=canonical_ref_camera,
    )
    renderer = EvaluationSceneRenderer()

    client, base_url = load_openai_compatible_client()
    pricing_map = fetch_model_pricing(client.api_key, base_url)

    user_prompt = (
        "Reconstruct the architectural interior shown in the attached reference photograph "
        "as a complete, explorable 3D Minecraft 1.20.4 interior.\n\n"
        f"Spatial constraints:\n"
        f"- Build bounds: x in [{bounds.min_x}, {bounds.max_x}], y in [{bounds.min_y}, {bounds.max_y}], z in [{bounds.min_z}, {bounds.max_z}]\n"
        f"- Maximum block budget: {max_blocks}\n"
        f"- Environment canonical spawn cell: {list(canonical_spawn)} (facing toward -Z)\n\n"
        "Use `mc_run_program` (primitives-only `world.set_block`/`world.fill`/`world.get_block`), "
        "`mc_set_block`, `mc_fill`, `mc_inspect_world`, and `mc_render_checkpoint` to verify alignment, "
        "then call `mc_submit` to irreversibly freeze the world."
    )

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(ref_image)}},
            ],
        },
    ]

    trajectory: list[dict[str, Any]] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    checkpoint_idx = 0
    tool_calls_count = 0

    t_rollout_start = time.perf_counter()
    print(f"[e2e] Starting rollout with model={AGENT_MODEL}, max_turns={MAX_TURNS}", flush=True)

    for turn in range(1, MAX_TURNS + 1):
        t_turn = time.perf_counter()
        resp = client.chat.completions.create(
            model=AGENT_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
            max_tokens=16384,
        )
        turn_latency_s = round(time.perf_counter() - t_turn, 3)
        choice = resp.choices[0]
        msg = choice.message
        p_tok = resp.usage.prompt_tokens if resp.usage else 0
        c_tok = resp.usage.completion_tokens if resp.usage else 0
        total_prompt_tokens += p_tok
        total_completion_tokens += c_tok

        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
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
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "assistant_text": msg.content or "",
            "tool_calls": [],
        }

        if not msg.tool_calls:
            trajectory.append(turn_record)
            if world.frozen:
                break
            messages.append(
                {
                    "role": "user",
                    "content": "You have not called `mc_submit` yet. Complete any remaining work and call `mc_submit`.",
                }
            )
            continue

        pending_images: list[tuple[str, Path]] = []

        for tc in msg.tool_calls:
            tool_calls_count += 1
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except Exception as exc:  # noqa: BLE001
                result_text = json.dumps({"ok": False, "error": f"Invalid JSON args: {exc}"})
                args = {"_raw": tc.function.arguments}
            else:
                try:
                    if fn_name == "mc_run_program":
                        res = run_program_atomic(
                            world,
                            args["code"],
                            reset_first=bool(args.get("reset_first", False)),
                            timeout_s=3.0,
                        )
                        result_text = json.dumps(
                            {
                                "ok": res.ok,
                                "exec_ms": res.exec_ms,
                                "wall_ms": res.wall_ms,
                                "block_count": res.total_blocks,
                                "error_kind": res.error_kind,
                                "error": res.error,
                                "rolled_back": not res.ok,
                            }
                        )
                    elif fn_name == "mc_set_block":
                        world.set_block(args["x"], args["y"], args["z"], args["block_state"])
                        result_text = json.dumps({"ok": True, "block_count": world.block_count})
                    elif fn_name == "mc_fill":
                        n = world.fill(
                            args["x1"],
                            args["y1"],
                            args["z1"],
                            args["x2"],
                            args["y2"],
                            args["z2"],
                            args["block_state"],
                        )
                        result_text = json.dumps(
                            {"ok": True, "cells_modified": n, "block_count": world.block_count}
                        )
                    elif fn_name == "mc_inspect_world":
                        result_text = json.dumps(world.summary(slice_y=args.get("slice_y")))
                    elif fn_name == "mc_render_checkpoint":
                        checkpoint_idx += 1
                        cdir = run_dir / "checkpoints" / f"checkpoint_{checkpoint_idx:02d}"
                        tmp_snap = WorldSnapshot(
                            blocks=world.blocks,
                            bounds=world.bounds,
                            spawn=world.spawn,
                            canonical_reference_camera=world.canonical_reference_camera,
                            max_blocks=world.max_blocks,
                            allowed_materials=None,
                            violations=dict(world.violations),
                        )
                        rres = renderer.render_shots(
                            tmp_snap,
                            shots=[
                                RenderShotSpec(
                                    name="canonical_reference_checkpoint",
                                    pos=canonical_ref_camera.pos,
                                    look_at=canonical_ref_camera.look_at,
                                    fov=canonical_ref_camera.fov,
                                )
                            ],
                            out_dir=cdir,
                        )
                        for cap in rres.captures:
                            pending_images.append((cap["name"], Path(cap["file"])))
                        result_text = json.dumps(
                            {
                                "ok": True,
                                "camera_owner": "trusted_environment",
                                "rendered": [c["name"] for c in rres.captures],
                            }
                        )
                    elif fn_name == "mc_submit":
                        snap = world.freeze(notes=str(args.get("notes", "")), submitted_by_agent=True)
                        result_text = json.dumps(
                            {
                                "ok": True,
                                "submitted": True,
                                "frozen": True,
                                "block_count": snap.block_count,
                            }
                        )
                    else:
                        result_text = json.dumps({"ok": False, "error": f"Unknown tool '{fn_name}'"})
                except (WorldFrozenError, WorldConstraintError, KeyError, TypeError, ValueError) as exc:
                    result_text = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_text})
            turn_record["tool_calls"].append(
                {"id": tc.id, "name": fn_name, "arguments": args, "result": result_text}
            )

        trajectory.append(turn_record)

        if pending_images and not world.frozen:
            img_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        "Checkpoint render from the environment's canonical reference camera. "
                        "Compare framing, orientation, and architecture against the reference photograph."
                    ),
                }
            ]
            for label, p in pending_images:
                img_content.append({"type": "text", "text": f"Checkpoint: {label}"})
                img_content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(p)}})
            messages.append({"role": "user", "content": img_content})

        if world.frozen:
            break

    rollout_duration_s = round(time.perf_counter() - t_rollout_start, 3)

    # ── Trusted Environment Post-Freeze Evaluation (individual components; NO committed aggregator) ──
    snapshot = world.freeze(notes="auto_frozen_at_max_turns", submitted_by_agent=world.frozen)
    verify_bundle = verify_and_render_artifacts(
        snapshot,
        out_dir=run_dir,
        reference_image=ref_image,
        num_interior_views=3,
        enable_showcase_comparison=True,
        eval_renders_subdir="renders",
    )
    det_result = verify_bundle["deterministic"]
    portfolio = verify_bundle["camera_portfolio"]
    render_result = verify_bundle["eval_render"]
    comparison_result = verify_bundle["comparison_eval_vs_showcase"]

    judge = HolisticMultimodalJudge(model=JUDGE_MODEL)
    candidate_views = format_candidate_view_labels(render_result.captures)
    judge_report = judge.evaluate(
        reference_image=ref_image,
        candidate_views=candidate_views,
        scene_metadata={
            "valid_interior_cameras": portfolio.valid_interior_cameras,
            "reachable_coverage_ratio": det_result.navigability.reachable_coverage_ratio,
        },
        client=client,
    )

    rollout_cost_usd = compute_cost_usd(
        AGENT_MODEL, total_prompt_tokens, total_completion_tokens, pricing_map
    )
    judge_cost_usd = (
        compute_cost_usd(
            JUDGE_MODEL,
            judge_report.usage["prompt_tokens"],
            judge_report.usage["completion_tokens"],
            pricing_map,
        )
        if judge_report.usage
        else 0.0
    )

    report = {
        "note": "Individual metrics reported directly; shared pipeline & reward weights intentionally deferred.",
        "deterministic": det_result.to_dict(),
        "camera_portfolio": portfolio.to_diagnostics_dict(),
        "rendering": {
            "backend": render_result.backend,
            "license_note": render_result.license_note,
            "total_wall_ms": render_result.total_wall_ms,
            "captures": render_result.captures,
            "comparison_eval_vs_showcase": comparison_result.to_dict(),
            "errors": render_result.errors,
        },
        "multimodal_judge": judge_report.to_dict(),
        "timing_s": {
            "agent_rollout_s": rollout_duration_s,
            "total_pipeline_s": round(time.perf_counter() - t_pipeline_start, 3),
        },
        "inference_cost": {
            "agent_model": AGENT_MODEL,
            "agent_cost_usd": round(rollout_cost_usd, 6),
            "judge_model": JUDGE_MODEL,
            "judge_cost_usd": round(judge_cost_usd, 6),
            "total_estimated_cost_usd": round(rollout_cost_usd + judge_cost_usd, 6),
        },
    }
    (run_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (run_dir / "trajectory.json").write_text(json.dumps(trajectory, indent=2) + "\n")
    print(f"[e2e] Saved individual-metrics evaluation report to {run_dir / 'evaluation_report.json'}")


if __name__ == "__main__":
    main()
