#!/usr/bin/env python3
"""Validation Gate 3: Minecraft-Accurate Navigability & Deterministic Verification.

Empirically validates `verifier.py` across a 14-case adversarial Minecraft obstacle &
structural integrity suite plus a 32x16x32 interior performance benchmark (< 5 ms target).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

ENV_DIR = Path(__file__).resolve().parents[2] / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    VoxelWorld,
    compute_navigability_bfs,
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


def main() -> None:
    t0 = time.perf_counter()
    cases: dict[str, dict] = {}

    # 1. Oriented stairs ascent & descent
    w = VoxelWorld(BuildBounds(min_x=0, max_x=11, min_y=0, max_y=7, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 11, 6, 5)
    w.fill(5, 1, 1, 10, 1, 4, "oak_planks")
    w.fill(4, 1, 1, 4, 5, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 4, 2, "air")
    w.set_block(4, 1, 2, "oak_stairs[facing=east,half=bottom]")
    nav = compute_navigability_bfs(w.freeze())
    cases["01_oriented_stairs_ascent"] = {
        "passed": (6, 2, 2) in nav.reachable_nodes and nav.reachable_coverage_ratio == 1.0,
        "coverage": nav.reachable_coverage_ratio,
        "compute_ms": nav.compute_ms,
    }

    # 2. Low headroom over stairs (ceiling at y=3 over stair at y=1 -> upper step 2.0 + 1.8 = 3.8 > 3.0 -> blocked)
    w = VoxelWorld(BuildBounds(min_x=0, max_x=11, min_y=0, max_y=7, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 11, 6, 5)
    w.fill(5, 1, 1, 10, 1, 4, "oak_planks")
    w.fill(4, 1, 1, 4, 5, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 2, 2, "air")  # y=3 stays solid stone_bricks!
    w.set_block(4, 1, 2, "oak_stairs[facing=east,half=bottom]")
    nav = compute_navigability_bfs(w.freeze())
    cases["02_stair_low_headroom_blocked"] = {
        "passed": (6, 2, 2) not in nav.reachable_nodes,
        "reachable_cells": nav.reachable_cells,
    }

    # 3. Bottom slab step-up (0.5m <= 0.6m) with adequate headroom -> passable
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 5, 5)
    w.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 3, 2, "air")
    w.set_block(4, 1, 2, "oak_slab[type=bottom]")
    nav = compute_navigability_bfs(w.freeze())
    cases["03_bottom_slab_walkable"] = {
        "passed": (7, 1, 2) in nav.reachable_nodes,
        "coverage": nav.reachable_coverage_ratio,
    }

    # 4. Bottom slab + ceiling at y=3 (1.5m < 1.8m headroom) -> blocked
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 5, 5)
    w.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 2, 2, "air")
    w.set_block(4, 1, 2, "oak_slab[type=bottom]")
    nav = compute_navigability_bfs(w.freeze())
    cases["04_bottom_slab_1_5m_headroom_blocked"] = {
        "passed": (7, 1, 2) not in nav.reachable_nodes,
        "inaccessible_components": nav.inaccessible_component_count,
    }

    # 5. Top slab ceiling obstruction (1.5m headroom) -> blocked
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 5, 5)
    w.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 2, 2, "air")
    w.set_block(4, 2, 2, "oak_slab[type=top]")  # [2.5, 3.0] -> 1.5m above floor y=1.0
    nav = compute_navigability_bfs(w.freeze())
    cases["05_top_slab_ceiling_blocked"] = {
        "passed": (7, 1, 2) not in nav.reachable_nodes,
    }

    # 6. Carpet walkable (0.0625m) under 2-block doorway (1.9375m >= 1.8m) -> passable
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 5, 5)
    w.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 2, 2, "air")
    w.set_block(4, 1, 2, "red_carpet")
    nav = compute_navigability_bfs(w.freeze())
    cases["06_carpet_doorway_passable"] = {
        "passed": (7, 1, 2) in nav.reachable_nodes,
    }

    # 7. 1-block crawl slit -> blocked
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 5, 5)
    w.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w.set_block(4, 1, 2, "air")  # only 1 block tall
    nav = compute_navigability_bfs(w.freeze())
    cases["07_1_block_crawl_slit_blocked"] = {
        "passed": (7, 1, 2) not in nav.reachable_nodes and nav.inaccessible_component_count == 1,
        "inaccessible_bboxes": nav.inaccessible_bboxes,
    }

    # 8. Wooden door (passable) vs closed iron door (blocked)
    w_wood = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w_wood, 0, 0, 0, 9, 5, 5)
    w_wood.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w_wood.set_block(4, 1, 2, "oak_door[facing=east,half=lower,open=false]")
    w_wood.set_block(4, 2, 2, "oak_door[facing=east,half=upper,open=false]")
    w_iron = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w_iron, 0, 0, 0, 9, 5, 5)
    w_iron.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w_iron.set_block(4, 1, 2, "iron_door[facing=east,half=lower,open=false]")
    w_iron.set_block(4, 2, 2, "iron_door[facing=east,half=upper,open=false]")
    cases["08_wooden_vs_iron_door"] = {
        "passed": (
            (7, 1, 2) in compute_navigability_bfs(w_wood.freeze()).reachable_nodes
            and (7, 1, 2) not in compute_navigability_bfs(w_iron.freeze()).reachable_nodes
        ),
    }

    # 9. 1.5m Fence cannot be jumped over
    w = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w, 0, 0, 0, 9, 6, 5)
    w.fill(4, 1, 1, 4, 1, 4, "oak_fence")
    nav = compute_navigability_bfs(w.freeze())
    cases["09_1_5m_fence_unjumpable"] = {
        "passed": (7, 1, 2) not in nav.reachable_nodes,
    }

    # 10. Jump step-up: allowed with 3-block headroom, blocked with 2-block ceiling over source
    w_ok = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w_ok, 0, 0, 0, 9, 6, 5)
    w_ok.fill(5, 1, 1, 8, 1, 4, "oak_planks")
    w_blk = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=6, min_z=0, max_z=5), spawn=(1, 1, 2))
    _shell(w_blk, 0, 0, 0, 9, 6, 5)
    w_blk.fill(5, 1, 1, 8, 1, 4, "oak_planks")
    w_blk.fill(1, 3, 1, 4, 3, 4, "stone_bricks")
    cases["10_jump_headroom_open_vs_trapped"] = {
        "passed": (
            (6, 2, 2) in compute_navigability_bfs(w_ok.freeze()).reachable_nodes
            and (6, 2, 2) not in compute_navigability_bfs(w_blk.freeze()).reachable_nodes
        ),
    }

    # 11. Safe drop (-3 ok) vs unsafe drop (-4 blocked)
    w_s = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=8, min_z=0, max_z=5), spawn=(2, 4, 2))
    _shell(w_s, 0, 0, 0, 9, 8, 5)
    w_s.fill(1, 1, 1, 4, 3, 4, "stone_bricks")
    w_u = VoxelWorld(BuildBounds(min_x=0, max_x=9, min_y=0, max_y=8, min_z=0, max_z=5), spawn=(2, 5, 2))
    _shell(w_u, 0, 0, 0, 9, 8, 5)
    w_u.fill(1, 1, 1, 4, 4, 4, "stone_bricks")
    cases["11_safe_vs_unsafe_drop"] = {
        "passed": (
            (6, 1, 2) in compute_navigability_bfs(w_s.freeze()).reachable_nodes
            and (6, 1, 2) not in compute_navigability_bfs(w_u.freeze()).reachable_nodes
        ),
    }

    # 12. Diagonal corner pinch blocked
    w = VoxelWorld(BuildBounds(min_x=0, max_x=7, min_y=0, max_y=5, min_z=0, max_z=7), spawn=(1, 1, 1))
    _shell(w, 0, 0, 0, 7, 5, 7)
    w.fill(3, 1, 1, 3, 4, 2, "stone_bricks")
    w.fill(1, 1, 3, 2, 4, 3, "stone_bricks")
    w.fill(3, 1, 4, 3, 4, 6, "stone_bricks")
    w.fill(4, 1, 3, 6, 4, 3, "stone_bricks")
    nav = compute_navigability_bfs(w.freeze())
    cases["12_diagonal_corner_pinch_blocked"] = {
        "passed": (3, 1, 3) not in nav.reachable_nodes,
    }

    # 13. Deterministic structural/multiblock/support verifier
    w = VoxelWorld(BuildBounds(min_x=0, max_x=7, min_y=0, max_y=6, min_z=0, max_z=7), spawn=(3, 1, 5))
    _shell(w, 0, 0, 0, 7, 5, 7)
    w.set_block(2, 2, 2, "red_carpet")
    w.set_block(4, 3, 4, "lantern[hanging=true]")
    w.set_block(3, 1, 0, "oak_door[facing=north,half=lower]")
    det = verify_deterministic(w.freeze())
    cases["13_multiblock_and_support_checks"] = {
        "passed": (
            det.bounds_compliant
            and det.budget_compliant
            and det.schema_valid
            and not det.multiblock_integrity_ok
            and not det.support_integrity_ok
        ),
        "multiblock_issues": det.multiblock_issues,
        "support_issues": det.support_issues,
    }

    # 14. Performance benchmark on full 32x16x32 interior
    b_big = BuildBounds(min_x=0, max_x=31, min_y=0, max_y=15, min_z=0, max_z=31)
    w_big = VoxelWorld(b_big, max_blocks=16000, spawn=(4, 1, 28))
    _shell(w_big, 0, 0, 0, 31, 8, 31)
    # Interior partition with doorway
    w_big.fill(15, 1, 1, 15, 7, 30, "white_concrete")
    w_big.fill(15, 1, 14, 15, 3, 16, "air")
    snap_big = w_big.freeze()
    nav_big = compute_navigability_bfs(snap_big)
    cases["14_32x16x32_benchmark"] = {
        "passed": nav_big.reachable_coverage_ratio == 1.0 and nav_big.inaccessible_component_count == 0,
        "compute_ms": nav_big.compute_ms,
        "total_interior_cells": nav_big.total_interior_cells,
        "reachable_cells": nav_big.reachable_cells,
        "roof_excluded": all(n[1] < 8 for n in nav_big.interior_nodes),
    }

    all_passed = all(c["passed"] for c in cases.values())
    results = {
        "gate": "Gate 3: Minecraft-Accurate Navigability & Deterministic Verification",
        "passed": all_passed,
        "cases_passed": f"{sum(c['passed'] for c in cases.values())}/{len(cases)}",
        "cases": cases,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    assert all_passed, "Gate 3 failed!"


if __name__ == "__main__":
    main()
