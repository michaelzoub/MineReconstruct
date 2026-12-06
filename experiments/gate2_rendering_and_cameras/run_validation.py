#!/usr/bin/env python3
"""Validation Gate 2: Trusted Rendering & Coverage-Driven Camera Planner.

Empirically validates:
1. Environment-owned canonical reference camera anchor + coverage-driven interior views.
2. Anti-clipping clearance (`>= 0.35` blocks from solid AABBs) and frustum occlusion/void guards
   across 4 contrasting geometries:
   - Furnished multi-room L-shaped suite (with rear alcove behind reference camera)
   - Cramped pillar-cluttered room
   - Completely solid unnavigable cube (`valid_interior_cameras == 0` graceful fallback)
   - Empty void (`valid_interior_cameras == 0` graceful fallback)
3. Actual headless rendering via `EvaluationSceneRenderer` on the L-shaped multi-room suite,
   verifying valid non-empty PNG captures and measuring per-view latency.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from PIL import Image

ENV_DIR = Path(__file__).resolve().parents[2] / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    EvaluationSceneRenderer,
    VoxelWorld,
    plan_evaluation_cameras,
    verify_deterministic,
)

OUT_DIR = Path(__file__).resolve().parent


def _shell(w: VoxelWorld, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int) -> None:
    w.fill(x1, y1, z1, x2, y1, z2, "oak_planks")
    w.fill(x1, y2, z1, x2, y2, z2, "spruce_planks")
    w.fill(x1, y1 + 1, z1, x2, y2 - 1, z1, "stone_bricks")
    w.fill(x1, y1 + 1, z2, x2, y2 - 1, z2, "stone_bricks")
    w.fill(x1, y1 + 1, z1, x1, y2 - 1, z2, "stone_bricks")
    w.fill(x2, y1 + 1, z1, x2, y2 - 1, z2, "stone_bricks")


def build_two_room_suite() -> VoxelWorld:
    b = BuildBounds(min_x=0, max_x=15, min_y=0, max_y=6, min_z=0, max_z=11)
    spawn = (3, 1, 9)
    ref_cam = CameraPose(pos=(3.5, 2.62, 9.5), look_at=(3.5, 2.4, 1.0), fov=72.0)
    w = VoxelWorld(b, max_blocks=4096, spawn=spawn, canonical_reference_camera=ref_cam)
    _shell(w, 0, 0, 0, 15, 6, 11)
    # Interior partition with doorway into secondary east library wing
    w.fill(7, 1, 1, 7, 5, 10, "white_concrete")
    w.fill(7, 1, 4, 7, 3, 6, "air")
    # Windows, bookshelves, carpets, hanging lanterns
    w.fill(15, 2, 3, 15, 4, 8, "glass")
    w.fill(1, 1, 1, 5, 3, 1, "bookshelf")
    w.fill(9, 1, 1, 13, 3, 1, "bookshelf")
    w.fill(2, 1, 4, 5, 1, 8, "red_carpet")
    w.fill(9, 1, 4, 13, 1, 8, "blue_carpet")
    w.set_block(3, 5, 5, "lantern[hanging=true]")
    w.set_block(11, 5, 5, "lantern[hanging=true]")
    return w


def build_pillar_cluttered_room() -> VoxelWorld:
    b = BuildBounds(min_x=0, max_x=11, min_y=0, max_y=5, min_z=0, max_z=11)
    spawn = (2, 1, 9)
    ref_cam = CameraPose(pos=(2.5, 2.62, 9.5), look_at=(8.5, 2.2, 2.0), fov=72.0)
    w = VoxelWorld(b, max_blocks=2000, spawn=spawn, canonical_reference_camera=ref_cam)
    _shell(w, 0, 0, 0, 11, 5, 11)
    for px in (3, 6, 8):
        for pz in (3, 6):
            w.fill(px, 1, pz, px, 4, pz, "stone_bricks")
    return w


def main() -> None:
    t0 = time.perf_counter()

    # 1. Two-room suite
    suite_snap = build_two_room_suite().freeze()
    suite_det = verify_deterministic(suite_snap)
    suite_port = plan_evaluation_cameras(suite_snap, nav=suite_det.navigability, num_interior_views=3)

    # 2. Cramped pillar-cluttered room
    pillar_snap = build_pillar_cluttered_room().freeze()
    pillar_port = plan_evaluation_cameras(pillar_snap, num_interior_views=3)

    # 3. Solid cube fallback
    w_solid = VoxelWorld(
        BuildBounds(min_x=0, max_x=7, min_y=0, max_y=5, min_z=0, max_z=7),
        max_blocks=1000,
        spawn=(3, 1, 5),
    )
    w_solid.fill(0, 0, 0, 7, 5, 7, "stone")
    solid_port = plan_evaluation_cameras(w_solid.freeze(), num_interior_views=3)

    # 4. Empty void fallback
    w_empty = VoxelWorld(
        BuildBounds(min_x=0, max_x=7, min_y=0, max_y=5, min_z=0, max_z=7),
        max_blocks=1000,
        spawn=(3, 1, 5),
    )
    empty_port = plan_evaluation_cameras(w_empty.freeze(), num_interior_views=3)

    # 5. Actual headless evaluation rendering of the two-room suite portfolio
    renders_dir = OUT_DIR / "renders_two_room_suite"
    renderer = EvaluationSceneRenderer()
    render_res = renderer.render_portfolio(suite_snap, suite_port, out_dir=renders_dir)

    valid_pngs = 0
    for cap in render_res.captures:
        p = Path(cap["file"])
        if p.exists() and p.stat().st_size > 2000:
            with Image.open(p) as im:
                if im.size == (800, 600):
                    valid_pngs += 1

    # Zero clipped or occluded interior views
    clipped_interior = sum(
        1
        for p in (suite_port, pillar_port)
        for c in p.cameras
        if c.role == "interior_coverage"
        and (not c.clearance_ok or c.near_occlusion_ratio > 0.30 or c.void_escape_ratio > 0.65)
    )

    passed = (
        suite_port.valid_interior_cameras == 3
        and pillar_port.valid_interior_cameras >= 1
        and solid_port.valid_interior_cameras == 0
        and solid_port.fallback_triggered is True
        and empty_port.valid_interior_cameras == 0
        and empty_port.fallback_triggered is True
        and clipped_interior == 0
        and valid_pngs == len(suite_port.cameras)
    )

    results = {
        "gate": "Gate 2: Trusted Rendering & Coverage-Driven Camera Planner",
        "passed": passed,
        "clipped_or_occluded_interior_views": clipped_interior,
        "two_room_suite": suite_port.to_diagnostics_dict(),
        "pillar_cluttered_room": pillar_port.to_diagnostics_dict(),
        "solid_cube_fallback": {
            "valid_interior_cameras": solid_port.valid_interior_cameras,
            "fallback_triggered": solid_port.fallback_triggered,
            "camera_count": len(solid_port.cameras),
        },
        "empty_void_fallback": {
            "valid_interior_cameras": empty_port.valid_interior_cameras,
            "fallback_triggered": empty_port.fallback_triggered,
            "camera_count": len(empty_port.cameras),
        },
        "headless_render": {
            "backend": render_res.backend,
            "license_note": render_res.license_note,
            "total_wall_ms": render_res.total_wall_ms,
            "valid_pngs": f"{valid_pngs}/{len(suite_port.cameras)}",
            "captures": render_res.captures,
            "errors": render_res.errors,
        },
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    assert passed, "Gate 2 failed!"


if __name__ == "__main__":
    main()
