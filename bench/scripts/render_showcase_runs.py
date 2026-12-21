#!/usr/bin/env python3
"""Post-hoc Minecraft 1.20.4 Showcase renderer (ModernArch 128x + Rethinking Voxels).

Loads any completed rollout's `reconstruction.schem`, optional `entities.json`, and
`evaluation_report.json` camera portfolio under `bench/eval_runs/prime_5interiors/`
(or a single `--run-dir`), renders high-resolution Showcase screenshots inside the
live Fabric 1.20.4 client (`Sodium + Iris + Rethinking Voxels + ModernArch 128x`),
composes the 3-column Reference | Evaluation | Showcase comparison sheet, updates
`evaluation_report.json`, and refreshes `summary.json` for the visual rollout viewer.

Examples:
    # Render Showcase screenshots for all runs in prime_5interiors
    python3 bench/scripts/render_showcase_runs.py

    # Render Showcase screenshots for one model or one interior
    python3 bench/scripts/render_showcase_runs.py --models z-ai/glm-5.4 --tasks brutalism_medium_kimbell_gallery

    # Render a single run directory directly
    python3 bench/scripts/render_showcase_runs.py --run-dir bench/eval_runs/prime_5interiors/z-ai__glm-5.4/mid_century_easy_living_room
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
ENV_DIR = REPO_ROOT / "env"
for p in (str(ENV_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from run_benchmark import DEFAULT_OUT_ROOT, model_slug, rebuild_summary  # noqa: E402
from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    ComparisonViewSpec,
    RenderShotSpec,
    WorldSnapshot,
    render_comparison_eval_vs_showcase,
)


def build_views_from_report(
    run_dir: Path,
    report: dict[str, Any],
    *,
    max_views: int = 3,
) -> list[ComparisonViewSpec]:
    """Select perspective evaluation cameras matching `evaluation_report.json`."""
    ref_path = run_dir / report["task"].get("reference_image", "reference.jpg")
    extra_refs = [
        run_dir / ex["file"]
        for ex in report["task"].get("extra_references", [])
        if (run_dir / ex["file"]).exists()
    ]
    cams = report.get("camera_portfolio", {}).get("cameras", [])
    persp = [c for c in cams if not c.get("cutaway") and c.get("preset", "perspective") == "perspective"]

    views: list[ComparisonViewSpec] = []
    for idx, cam in enumerate(persp[: max(1, max_views)]):
        ref_img = ref_path if idx == 0 else (extra_refs[idx - 1] if idx - 1 < len(extra_refs) else None)
        views.append(
            ComparisonViewSpec(
                label=f"{idx + 1:02d} — {cam['name']}",
                shot=RenderShotSpec(
                    name=cam["name"],
                    pos=tuple(float(v) for v in cam["pos"]),  # type: ignore[arg-type]
                    look_at=tuple(float(v) for v in cam["look_at"]),  # type: ignore[arg-type]
                    fov=float(cam.get("fov", 72.0)),
                    preset="perspective",
                    cutaway=False,
                    role=str(cam.get("role", "interior_coverage")),
                ),
                reference_image=ref_img if (ref_img and ref_img.exists()) else None,
            )
        )
    if not views:
        ccam = report["task"]["canonical_reference_camera"]
        views.append(
            ComparisonViewSpec(
                label="01 — Reference-Aligned View",
                shot=RenderShotSpec(
                    name="01_reference_aligned",
                    pos=tuple(float(v) for v in ccam["pos"]),  # type: ignore[arg-type]
                    look_at=tuple(float(v) for v in ccam["look_at"]),  # type: ignore[arg-type]
                    fov=float(ccam.get("fov", 72.0)),
                    preset="perspective",
                    cutaway=False,
                    role="reference_aligned",
                ),
                reference_image=ref_path if ref_path.exists() else None,
            )
        )
    return views


def render_showcase_for_run(
    run_dir: Path,
    *,
    width: int = 1280,
    height: int = 720,
    time_of_day: int = 2400,
    settle_seconds: float = 2.0,
    max_views: int = 3,
    force: bool = False,
) -> dict[str, Any]:
    """Run live Minecraft Showcase rendering for one completed rollout directory."""
    report_path = run_dir / "evaluation_report.json"
    schem_path = run_dir / "reconstruction.schem"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing evaluation_report.json in {run_dir}")
    if not schem_path.exists():
        raise FileNotFoundError(f"Missing reconstruction.schem in {run_dir}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        not force
        and report.get("rendering", {}).get("showcase_available")
        and report.get("rendering", {}).get("showcase_captures")
    ):
        print(f"[skip] Showcase already rendered: {run_dir}", flush=True)
        return report

    w, h, l, blocks = parse_sponge_schem_v2(schem_path)
    b_info = report["task"]["bounds"]
    b_min = b_info.get("min", [0, 0, 0])
    b_max = b_info.get("max", [w - 1, h - 1, l - 1])
    bounds = BuildBounds(
        min_x=int(b_min[0]),
        max_x=max(int(b_max[0]), int(b_min[0]) + w - 1),
        min_y=int(b_min[1]),
        max_y=max(int(b_max[1]), int(b_min[1]) + h - 1),
        min_z=int(b_min[2]),
        max_z=max(int(b_max[2]), int(b_min[2]) + l - 1),
    )

    # Offset blocks if bounds.min != (0, 0, 0)
    ox, oy, oz = bounds.min_x, bounds.min_y, bounds.min_z
    if (ox, oy, oz) != (0, 0, 0):
        blocks = {(x + ox, y + oy, z + oz): st for (x, y, z), st in blocks.items()}

    entities: tuple[dict[str, Any], ...] = ()
    ent_path = run_dir / "entities.json"
    if ent_path.exists():
        entities = tuple(json.loads(ent_path.read_text(encoding="utf-8")))

    spawn = tuple(int(v) for v in report["task"]["canonical_spawn"])
    ccam_dict = report["task"]["canonical_reference_camera"]
    canonical_cam = CameraPose(
        pos=tuple(float(v) for v in ccam_dict["pos"]),  # type: ignore[arg-type]
        look_at=tuple(float(v) for v in ccam_dict["look_at"]),  # type: ignore[arg-type]
        fov=float(ccam_dict.get("fov", 72.0)),
    )

    snapshot = WorldSnapshot(
        blocks=blocks,
        bounds=bounds,
        spawn=spawn,  # type: ignore[arg-type]
        canonical_reference_camera=canonical_cam,
        max_blocks=int(report["task"]["max_blocks"]),
        allowed_materials=None,
        violations={},
        submitted_by_agent=bool(report.get("rollout", {}).get("submitted_by_agent", False)),
        entities=entities,
    )

    views = build_views_from_report(run_dir, report, max_views=max_views)
    print(
        f"[showcase] Rendering {report['model_id']} / {report['task']['task_id']} "
        f"({len(views)} views, {len(blocks)} blocks, {len(entities)} entities, {width}x{height})...",
        flush=True,
    )
    comp = render_comparison_eval_vs_showcase(
        snapshot,
        out_dir=run_dir,
        views=views,
        showcase_width=width,
        showcase_height=height,
        time_of_day=time_of_day,
        settle_seconds=settle_seconds,
        enable_showcase=True,
    )

    rel_showcase: list[dict[str, Any]] = []
    for cap in comp.showcase_captures:
        if not cap.get("captured") or not cap.get("file"):
            continue
        p = Path(cap["file"])
        try:
            rel_file = str(p.relative_to(run_dir))
        except ValueError:
            rel_file = str(p)
        rel_showcase.append(
            {
                "name": cap["name"],
                "file": str(p),
                "rel_file": rel_file,
                "method": cap.get("method"),
                "bytes": cap.get("bytes"),
                "capture_ms": cap.get("capture_ms"),
            }
        )

    report.setdefault("rendering", {})
    report["rendering"]["showcase_available"] = comp.showcase_available
    report["rendering"]["showcase_captures"] = rel_showcase
    report["rendering"]["showcase_errors"] = comp.errors
    if comp.comparison_sheet.exists():
        rel_sheet = str(comp.comparison_sheet.relative_to(run_dir))
        report["rendering"]["comparison_sheet"] = rel_sheet
        report.setdefault("artifacts", {})["comparison_sheet"] = rel_sheet

    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[showcase] DONE {report['model_id']} / {report['task']['task_id']}: "
        f"showcase_ok={comp.showcase_available}, captured={len(rel_showcase)}/{len(views)}, "
        f"sheet={comp.comparison_sheet.name}",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-hoc Minecraft 1.20.4 Showcase renderer for completed MineReconstruct runs."
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Root benchmark directory containing <model_slug>/<task_id>/ runs.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Optional single run directory to render directly.",
    )
    parser.add_argument("--models", nargs="*", default=None, help="Filter by model ID or slug.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Filter by task ID.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--time-of-day", type=int, default=2400)
    parser.add_argument("--settle-seconds", type=float, default=2.0)
    parser.add_argument("--max-views", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="Re-render even if Showcase captures exist.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir is not None:
        rd = args.run_dir.resolve()
        render_showcase_for_run(
            rd,
            width=args.width,
            height=args.height,
            time_of_day=args.time_of_day,
            settle_seconds=args.settle_seconds,
            max_views=args.max_views,
            force=args.force,
        )
        # Refresh summary.json if inside a runs_dir hierarchy
        possible_root = rd.parents[1]
        if (possible_root / "summary.json").exists():
            rebuild_summary(possible_root)
        return

    runs_dir = args.runs_dir.resolve()
    allowed_models = (
        {m for m in args.models} | {model_slug(m) for m in args.models}
        if args.models
        else None
    )
    allowed_tasks = set(args.tasks) if args.tasks else None

    targets: list[Path] = []
    for rp in sorted(runs_dir.glob("*/*/evaluation_report.json")):
        rd = rp.parent
        mslug = rd.parent.name
        tid = rd.name
        if allowed_models is not None and mslug not in allowed_models:
            continue
        if allowed_tasks is not None and tid not in allowed_tasks:
            continue
        if (rd / "reconstruction.schem").exists():
            targets.append(rd)

    if not targets:
        print(f"[showcase] No matching runs found under {runs_dir}")
        return

    print(f"[showcase] Rendering {len(targets)} rollout(s) with ModernArch 128x + Rethinking Voxels...", flush=True)
    for rd in targets:
        render_showcase_for_run(
            rd,
            width=args.width,
            height=args.height,
            time_of_day=args.time_of_day,
            settle_seconds=args.settle_seconds,
            max_views=args.max_views,
            force=args.force,
        )
        rebuild_summary(runs_dir)


if __name__ == "__main__":
    main()
