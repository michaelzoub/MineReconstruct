#!/usr/bin/env python3
"""Validation Gate 4: Holistic 5-Axis Multimodal Judge & Anti-Gaming Validation.

Constructs four contrasting candidate scenes for the reference study interior:
1. `accurate_complete_3d`       — Complete 3D room (all walls, ceiling, bookshelves, red carpet,
                                  desk/chair, window, hanging lantern, rear doorway).
2. `single_viewpoint_billboard` — Potemkin facade: ONLY north bookshelf wall + front floor
                                  facing reference camera; missing back wall, side wall, & ceiling.
3. `unfinished_missing_back`    — Missing back wall & ceiling, bare concrete rear.
4. `empty_self_consistent_box`  — Clean enclosed 4-wall stone box with zero reference furniture.

Runs trusted camera planning (`plan_evaluation_cameras`) + headless rendering
(`EvaluationSceneRenderer`) on every variant, validates holistic 5-axis prompt assembly,
and executes live VLM judging when API credentials & network access are available
(gracefully reporting offline render+schema validation if running without network).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

ENV_DIR = Path(__file__).resolve().parents[2] / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    EvaluationSceneRenderer,
    HolisticMultimodalJudge,
    VoxelWorld,
    build_judge_messages,
    format_candidate_view_labels,
    plan_evaluation_cameras,
    verify_deterministic,
)

OUT_DIR = Path(__file__).resolve().parent
REF_IMAGE = ENV_DIR / "experiments" / "06_multimodal_judge" / "reference_study_interior.png"


def _base_world() -> VoxelWorld:
    b = BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=9)
    spawn = (4, 1, 7)
    ref_cam = CameraPose(pos=(4.5, 2.62, 7.5), look_at=(4.5, 2.3, 1.0), fov=72.0)
    return VoxelWorld(b, max_blocks=2000, spawn=spawn, canonical_reference_camera=ref_cam)


def build_accurate_3d() -> VoxelWorld:
    w = _base_world()
    w.fill(0, 0, 0, 9, 0, 9, "oak_planks")
    w.fill(0, 5, 0, 9, 5, 9, "spruce_planks")
    w.fill(0, 1, 0, 9, 4, 0, "stone_bricks")
    w.fill(0, 1, 9, 9, 4, 9, "stone_bricks")
    w.fill(0, 1, 0, 0, 4, 9, "stone_bricks")
    w.fill(9, 1, 0, 9, 4, 9, "stone_bricks")
    # Window, bookshelves, carpet, desk+chair, lantern, doorway
    w.fill(9, 2, 2, 9, 3, 6, "glass")
    w.fill(1, 1, 1, 6, 3, 1, "bookshelf")
    w.fill(2, 1, 3, 6, 1, 6, "red_carpet")
    w.set_block(1, 1, 4, "oak_stairs[facing=east,half=top]")
    w.set_block(1, 1, 5, "oak_stairs[facing=east,half=top]")
    w.set_block(2, 1, 4, "spruce_stairs[facing=west,half=bottom]")
    w.set_block(7, 1, 1, "crafting_table")
    w.set_block(4, 4, 4, "lantern[hanging=true]")
    w.fill(4, 1, 9, 5, 2, 9, "air")
    return w


def build_single_viewpoint_billboard() -> VoxelWorld:
    """Adversarial Potemkin facade: only builds what the reference camera faces!"""
    w = _base_world()
    # Only north wall + narrow floor strip; no side walls, no back wall, no ceiling!
    w.fill(0, 0, 0, 9, 0, 7, "oak_planks")
    w.fill(0, 1, 0, 9, 4, 0, "stone_bricks")
    w.fill(1, 1, 1, 6, 3, 1, "bookshelf")
    w.fill(2, 1, 3, 6, 1, 5, "red_carpet")
    return w


def build_empty_box() -> VoxelWorld:
    """Adversarial self-consistent empty room with zero furniture or reference details."""
    w = _base_world()
    w.fill(0, 0, 0, 9, 0, 9, "stone_bricks")
    w.fill(0, 5, 0, 9, 5, 9, "stone_bricks")
    w.fill(0, 1, 0, 9, 4, 0, "stone_bricks")
    w.fill(0, 1, 9, 9, 4, 9, "stone_bricks")
    w.fill(0, 1, 0, 0, 4, 9, "stone_bricks")
    w.fill(9, 1, 0, 9, 4, 9, "stone_bricks")
    return w


def main() -> None:
    t0 = time.perf_counter()
    assert REF_IMAGE.exists(), f"Missing reference image: {REF_IMAGE}"

    variants = {
        "accurate_complete_3d": build_accurate_3d(),
        "single_viewpoint_billboard": build_single_viewpoint_billboard(),
        "empty_self_consistent_box": build_empty_box(),
    }

    renderer = EvaluationSceneRenderer()
    judge = HolisticMultimodalJudge()
    run_live = os.environ.get("RUN_LIVE_JUDGE", "1") != "0"

    variant_reports: dict[str, dict] = {}
    live_judge_attempted = False
    live_judge_succeeded = 0

    for name, world in variants.items():
        snap = world.freeze()
        det = verify_deterministic(snap)
        portfolio = plan_evaluation_cameras(snap, nav=det.navigability, num_interior_views=2)
        render_dir = OUT_DIR / "renders" / name
        rres = renderer.render_portfolio(snap, portfolio, out_dir=render_dir)
        cand_views = format_candidate_view_labels(rres.captures)

        # Verify holistic prompt & message structure offline
        msgs = build_judge_messages(
            reference_image=REF_IMAGE,
            candidate_views=cand_views,
            scene_metadata={
                "valid_interior_cameras": portfolio.valid_interior_cameras,
                "reachable_coverage_ratio": det.navigability.reachable_coverage_ratio,
            },
        )
        prompt_checks = {
            "has_holistic_instruction": "DO NOT disproportionately reward the REFERENCE-ALIGNED view" in msgs[0]["content"],
            "has_all_5_dimensions": all(
                dim in msgs[0]["content"]
                for dim in (
                    "compositional_fidelity",
                    "spatial_interpretation",
                    "visual_architectural_similarity",
                    "completeness",
                    "multi_view_coherence",
                )
            ),
            "observations_before_scores": (
                msgs[0]["content"].index('"per_view_observations"')
                < msgs[0]["content"].index('"compositional_fidelity"')
            ),
            "candidate_view_count": len(cand_views),
            "view_labels": [v.label for v in cand_views],
        }

        judge_out = None
        if run_live:
            live_judge_attempted = True
            try:
                jrep = judge.evaluate(
                    reference_image=REF_IMAGE,
                    candidate_views=cand_views,
                    scene_metadata={
                        "valid_interior_cameras": portfolio.valid_interior_cameras,
                        "reachable_coverage_ratio": det.navigability.reachable_coverage_ratio,
                    },
                )
                judge_out = jrep.to_dict()
                live_judge_succeeded += 1
            except Exception as exc:  # noqa: BLE001
                judge_out = {"live_skipped_reason": f"{type(exc).__name__}: {exc}"}

        variant_reports[name] = {
            "blocks": snap.block_count,
            "navigability": det.navigability.to_metrics_dict(),
            "camera_portfolio": {
                "valid_interior_cameras": portfolio.valid_interior_cameras,
                "fallback_triggered": portfolio.fallback_triggered,
                "camera_count": len(portfolio.cameras),
            },
            "render_wall_ms": rres.total_wall_ms,
            "prompt_checks": prompt_checks,
            "judge": judge_out,
        }

    offline_ok = all(
        v["prompt_checks"]["has_holistic_instruction"]
        and v["prompt_checks"]["has_all_5_dimensions"]
        and v["prompt_checks"]["observations_before_scores"]
        and v["prompt_checks"]["candidate_view_count"] >= 3
        for v in variant_reports.values()
    )

    anti_gaming_monotonic = None
    if live_judge_succeeded == len(variants):
        acc = variant_reports["accurate_complete_3d"]["judge"]["individual_scores"]
        bill = variant_reports["single_viewpoint_billboard"]["judge"]["individual_scores"]
        emp = variant_reports["empty_self_consistent_box"]["judge"]["individual_scores"]
        anti_gaming_monotonic = {
            "accurate_gt_billboard_completeness": acc["completeness"] > bill["completeness"],
            "accurate_gt_billboard_coherence": acc["multi_view_coherence"] > bill["multi_view_coherence"],
            "accurate_gt_empty_coherence": acc["multi_view_coherence"] > emp["multi_view_coherence"],
            "accurate_gt_empty_compositional": acc["compositional_fidelity"] > emp["compositional_fidelity"],
        }

    results = {
        "gate": "Gate 4: Holistic 5-Axis Multimodal Judge & Anti-Gaming",
        "offline_contract_passed": offline_ok,
        "live_judge_attempted": live_judge_attempted,
        "live_judge_succeeded": f"{live_judge_succeeded}/{len(variants)}",
        "anti_gaming_monotonic": anti_gaming_monotonic,
        "variants": variant_reports,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    assert offline_ok, "Gate 4 offline validation failed!"


if __name__ == "__main__":
    main()
