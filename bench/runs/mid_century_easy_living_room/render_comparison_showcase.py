#!/usr/bin/env python3
"""Render Evaluation vs. Showcase comparison views for `mid_century_easy_living_room`.

Uses `mine_reconstruct.render_comparison_eval_vs_showcase` against the frozen
`reconstruction.schem` without altering any geometry, saving:
  - `comparison_evaluation/*.png`
  - `comparison_showcase/*.png`
  - `comparison_eval_vs_showcase.png`
  - `comparison_results.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
ENV_DIR = REPO_ROOT / "env"
SCRIPTS_DIR = REPO_ROOT / "bench" / "scripts"
REF_DIR = ENV_DIR / "data" / "eval" / "mid_century" / "easy_living_room"
for p in (ENV_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    ComparisonViewSpec,
    RenderShotSpec,
    WorldSnapshot,
    render_comparison_eval_vs_showcase,
)

COMPARISON_VIEWS: list[ComparisonViewSpec] = [
    ComparisonViewSpec(
        label="01 — Primary Living Room View (Canonical Reference Angle)",
        reference_image=REF_DIR / "primary.jpg",
        shot=RenderShotSpec(
            name="01_primary_living_room",
            pos=(4.4, 2.62, 13.4),
            look_at=(9.2, 2.55, 2.2),
            fov=72.0,
        ),
    ),
    ComparisonViewSpec(
        label="02 — Opposite View: Timber Ceiling, Window Wall & Seating",
        reference_image=REF_DIR / "perspective_2.jpg",
        shot=RenderShotSpec(
            name="02_millwork_and_windows",
            pos=(12.2, 2.62, 11.5),
            look_at=(2.8, 2.35, 5.5),
            fov=72.0,
        ),
    ),
    ComparisonViewSpec(
        label="03 — Corner Glazing, Sofa & Exterior Foliage",
        reference_image=REF_DIR / "perspective_3.jpg",
        shot=RenderShotSpec(
            name="03_corner_glazing",
            pos=(9.5, 2.62, 9.2),
            look_at=(2.5, 2.35, 2.2),
            fov=72.0,
        ),
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Evaluation vs. Showcase comparison PNG for mid_century_easy_living_room."
    )
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "comparison_eval_vs_showcase.png",
        help="Output comparison PNG path.",
    )
    args = parser.parse_args()

    schem_path = OUT_DIR / "reconstruction.schem"
    w, h, l, blocks = parse_sponge_schem_v2(schem_path)
    bounds = BuildBounds(min_x=0, max_x=w - 1, min_y=0, max_y=h - 1, min_z=0, max_z=l - 1)
    snapshot = WorldSnapshot(
        blocks=blocks,
        bounds=bounds,
        spawn=(5, 1, 13),
        canonical_reference_camera=CameraPose(
            pos=(4.4, 2.62, 13.4),
            look_at=(9.2, 2.55, 2.2),
            fov=72.0,
        ),
        max_blocks=4096,
        allowed_materials=None,
        violations={},
    )

    print(f"[compare] Loaded {len(blocks)} blocks ({w}x{h}x{l}) from {schem_path}", flush=True)
    res = render_comparison_eval_vs_showcase(
        snapshot,
        out_dir=OUT_DIR,
        views=COMPARISON_VIEWS,
        time_of_day=2400,
        settle_seconds=2.5,
        enable_showcase=True,
        compose_only=args.compose_only,
        sheet_filename=args.out.name,
    )
    print(json.dumps({"ok": True, **res.to_dict()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
