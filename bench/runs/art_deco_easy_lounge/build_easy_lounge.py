"""Procedural 3D Minecraft reconstruction of Art Deco Cocktail Lounge (art_deco_easy_lounge).

Built strictly inside the task's recommended_bounds (16 x 9 x 16: x=0..15, y=0..8, z=0..15)
with a canonical reference camera anchor used both for the construction-phase alignment
checkpoint and for final Showcase rendering.

Key architectural elements from env/data/eval/art_deco/easy_lounge/primary.jpg:
- Bold checkered polished dark/cream stone floor (polished_blackstone + smooth_quartz)
- Rich dark walnut vertical wood paneling (stripped_dark_oak_log) with stepped alcove geometry
- Centered geometric stepped-rectangle Art Deco wall mosaic in charcoal, warm taupe, and cream
- Continuous wrap-around ochre-tan velvet banquette (yellow_terracotta + sandstone seat slabs + pillows)
- Intimate round cocktail tables with lit candles, dark wood & slate-green armchairs, and central cognac ottoman
- Flanking warm brass-and-cream table lamps + geometric coffered ceiling & brass V-chandelier
- Veined marble pilaster opening on the right glimpsing a warmly lit adjacent lounge alcove
"""

from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
E2E_DIR = REPO_ROOT / "bench" / "scripts"
EXP09_DIR = REPO_ROOT / "experiments" / "09_strategy_comparison"
sys.path.insert(0, str(EXP09_DIR))
sys.path.insert(0, str(E2E_DIR))

from voxel_sim import Bounds, base_block_name  # noqa: E402
from run_e2e import ValidatedVoxelSimulator, load_block_schema  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent

# Canonical reference camera anchor (centered symmetrically on x=7.5..8.0 looking straight North -Z)
CANONICAL_REF_CAMERA = {
    "name": "01_reference_aligned",
    "pos": [8.0, 2.75, 13.6],
    "target": [8.0, 3.05, 1.0],
    "fov": 68.0,
}


def build_easy_lounge(sim: ValidatedVoxelSimulator) -> dict[str, Any]:
    """Build the Wood-Paneled Geometric Art Deco Cocktail Lounge inside [0..15, 0..8, 0..15]."""
    # ── 1. Checkered Polished Marble Floor (y = 0) ──
    for x in range(0, 16):
        for z in range(0, 16):
            mat = "polished_blackstone" if (x + z) % 2 == 0 else "smooth_quartz"
            sim.set_block(x, 0, z, mat)

    # ── 2. Outer Shell & Dark Walnut Vertical Wood Paneling (y = 1..7) ──
    # Back wall (z = 0): solid walnut exterior backing + z = 1 inner feature paneling inside alcove
    sim.fill(0, 1, 0, 15, 7, 0, "dark_oak_planks")
    # Recessed back alcove wall (x = 1..12, z = 1, y = 1..7) — vertical walnut paneling
    for x in range(1, 13):
        for y in range(1, 8):
            mat = "stripped_dark_oak_log[axis=y]" if y in (2, 3, 4, 5, 6) else "dark_oak_planks"
            sim.set_block(x, y, 1, mat)

    # Left stepped walnut alcove wing:
    # Inner alcove return wall: x = 1, z = 1..5
    # Stepped-out foreground left wall: x = 0, z = 5..15 (with walnut panel return at x = 1, z = 5)
    for z in range(1, 6):
        for y in range(1, 8):
            sim.set_block(1, y, z, "stripped_dark_oak_log[axis=y]" if 2 <= y <= 6 else "dark_oak_planks")
    for z in range(0, 16):
        for y in range(1, 8):
            sim.set_block(0, y, z, "stripped_dark_oak_log[axis=y]" if 2 <= y <= 6 else "dark_oak_planks")

    # Right stepped walnut alcove return (x = 12, z = 1..5) + Veined Marble Pilaster at (13, z = 5)
    # Opens on the right (x = 13..15, z = 6..14) into the dimly-lit adjacent cocktail bar!
    for z in range(1, 6):
        for y in range(1, 8):
            sim.set_block(12, y, z, "stripped_dark_oak_log[axis=y]" if 2 <= y <= 6 else "dark_oak_planks")
    # Crisp pale veined marble pilaster framing the right-side opening (just like primary.jpg right edge!)
    for y in range(1, 8):
        sim.set_block(13, y, 5, "diorite" if y % 2 == 0 else "calcite")
        sim.set_block(13, y, 1, "dark_oak_planks")

    # Adjacent right-hand dimly-lit lounge alcove (x = 13..15, z = 1..15) so the glimpse feels deep & rich
    for z in range(0, 16):
        for y in range(1, 8):
            sim.set_block(15, y, z, "polished_deepslate" if y % 3 == 0 else "dark_oak_planks")
    # Marble accent column & warm glowing pendant lamps inside the adjacent right lounge (primary.jpg far right!)
    for y in range(1, 7):
        sim.set_block(14, y, 3, "polished_diorite" if y % 2 == 0 else "calcite")
    sim.set_block(14, 4, 2, "lantern[hanging=true]")
    sim.set_block(14, 5, 2, "chain[axis=y]")
    sim.set_block(14, 6, 2, "chain[axis=y]")
    sim.set_block(14, 4, 8, "lantern[hanging=true]")
    sim.set_block(14, 5, 8, "chain[axis=y]")
    sim.set_block(14, 6, 8, "chain[axis=y]")
    # Small distant booth & warm lamp in right-hand background
    sim.set_block(14, 1, 1, "dark_oak_stairs[facing=south,half=bottom]")
    sim.set_block(14, 2, 1, "ochre_froglight")

    # South back wall enclosing the lounge (z = 15, x = 0..15) with a grand marble-framed entry arch
    for x in range(1, 15):
        for y in range(1, 8):
            sim.set_block(x, y, 15, "stripped_dark_oak_log[axis=y]" if 2 <= y <= 6 else "dark_oak_planks")
    # Centered double doorway arch (x = 7..8, y = 1..3, z = 15) trimmed with diorite/gold
    sim.fill(7, 1, 15, 8, 3, 15, "air")
    for y in range(1, 4):
        sim.set_block(6, y, 15, "polished_diorite")
        sim.set_block(9, y, 15, "polished_diorite")
    sim.set_block(7, 4, 15, "polished_diorite")
    sim.set_block(8, 4, 15, "polished_diorite")

    # ── 3. Dark Coffered Art Deco Ceiling & Geometric Brass V-Chandelier (y = 7..8) ──
    # Full roof deck at y = 8
    sim.fill(0, 8, 0, 15, 8, 15, "dark_oak_planks")
    # Dropped perimeter soffit beam at y = 7 framing a recessed central coffer (x = 4..11, z = 4..11)
    sim.fill(1, 7, 1, 14, 7, 14, "dark_oak_planks")
    sim.fill(4, 7, 4, 11, 7, 11, "air")
    # Warm recessed cove-light perimeter tucked cleanly inside the ceiling coffer at y = 8
    for x in range(4, 12):
        sim.set_block(x, 8, 4, "ochre_froglight" if x in (5, 7, 8, 10) else "smooth_quartz")
        sim.set_block(x, 8, 11, "ochre_froglight" if x in (5, 7, 8, 10) else "smooth_quartz")
    for z in range(5, 11):
        sim.set_block(4, 8, z, "ochre_froglight" if z in (6, 9) else "smooth_quartz")
        sim.set_block(11, 8, z, "ochre_froglight" if z in (6, 9) else "smooth_quartz")
    # Inner coffer ceiling panel (smooth dark bronze/stone)
    sim.fill(5, 8, 5, 10, 8, 10, "polished_deepslate")

    # Geometric Brass V-Strut Ceiling Chandelier hanging dead-center (x = 6..8, z = 6..7, y = 6..7)
    # Sleek metallic V-arms converging to a warm brass hub (matches upper-center of primary.jpg!)
    sim.set_block(6, 7, 6, "lightning_rod[facing=down]")
    sim.set_block(8, 7, 6, "lightning_rod[facing=down]")
    sim.set_block(7, 7, 6, "ochre_froglight")
    sim.set_block(7, 6, 6, "heavy_weighted_pressure_plate")
    # Actually place solid hub at y=6 so chandelier reads crisply from below
    sim.set_block(7, 6, 6, "waxed_cut_copper_slab[type=top]")

    # ── 4. Hero Geometric Art Deco Wall Mosaic Artwork (z = 1, x = 3..10, y = 3..6) ──
    # Exact stepped rectangular composition in charcoal (D), warm taupe (M), and ivory cream (C)
    # Matching primary.jpg's bold centered geometric relief!
    art_palette = {
        "D": "gray_concrete",           # deep charcoal-umber rectangles
        "M": "light_gray_terracotta",   # warm taupe-khaki rectangles
        "C": "smooth_quartz",           # crisp warm ivory rectangles
        "L": "light_gray_concrete",     # soft stone-gray rectangles
    }
    # 8 blocks wide (x = 3..10, dead centered inside x = 2..11 alcove!) x 4 blocks tall (y = 6 down to 3)
    art_rows = [
        "DMCMMMCD",  # y = 6 (top)
        "DMDCCMMD",  # y = 5
        "CMDCLLDM",  # y = 4
        "CDDMCDDM",  # y = 3 (bottom)
    ]
    for row_idx, row_str in enumerate(art_rows):
        y = 6 - row_idx
        for col_idx, code in enumerate(row_str):
            x = 3 + col_idx
            sim.set_block(x, y, 1, art_palette[code])

    # Subtle dark frame surround around the geometric mosaic on z = 1 (x = 2 and x = 11 stay walnut)
    # Plus two warm cream-and-brass table lamps flanking the artwork on narrow walnut pedestals!
    for lamp_x in (2, 11):
        sim.set_block(lamp_x, 2, 2, "lightning_rod[facing=up]")
        sim.set_block(lamp_x, 3, 2, "ochre_froglight")

    # Left foreground warm wall sconce (visible on the far-left edge of primary.jpg!)
    sim.set_block(1, 4, 10, "smooth_quartz_stairs[facing=west,half=top]")
    sim.set_block(1, 5, 10, "lantern[hanging=false]")

    # ── 5. Wrap-Around Ochre-Tan Velvet Banquette (y = 1..2) ──
    # Continuous curved U-shaped banquette hugging the back & stepped side walls:
    # - Plush backrest row: y = 1 full yellow_terracotta + y = 2 cut_sandstone_slab[type=bottom] (1.5m tall!)
    # - Seat cushion row: y = 1 smooth_sandstone_slab[type=bottom] (0.5m seat height) + cream pillows
    backrest_cells = [
        # Back alcove stretch (z = 2, x = 2..11)
        *[(x, 2) for x in range(2, 12)],
        # Left alcove curve (x = 2, z = 3..5) stepping out to foreground left wing (x = 1, z = 6..11)
        (2, 3), (2, 4), (2, 5),
        (1, 6), (1, 7), (1, 8), (1, 9), (1, 10), (1, 11),
        # Right alcove curve (x = 11, z = 3..5) stepping out to foreground right wing (x = 12, z = 6..9)
        (11, 3), (11, 4), (11, 5),
        (12, 6), (12, 7), (12, 8), (12, 9),
    ]
    for bx, bz in backrest_cells:
        sim.set_block(bx, 1, bz, "yellow_terracotta")
        if (bx, bz) not in ((2, 2), (11, 2)):
            sim.set_block(bx, 2, bz, "yellow_terracotta" if bz == 2 else "cut_sandstone_slab[type=bottom]")
            if bz == 2:
                # Keep back crest sleek at 1.5m so flanking lamps (y=3) & artwork (y=3..6) shine cleanly above!
                sim.set_block(bx, 2, bz, "cut_sandstone_slab[type=bottom]")

    seat_cells = [
        # Back seat row (z = 3, x = 3..10)
        *[(x, 3) for x in range(3, 11)],
        # Left curved seat row
        (3, 4), (3, 5),
        (2, 6), (2, 7), (2, 8), (2, 9), (2, 10),
        # Right curved seat row
        (10, 4), (10, 5),
        (11, 6), (11, 7), (11, 8), (11, 9),
    ]
    for sx, sz in seat_cells:
        sim.set_block(sx, 1, sz, "yellow_terracotta")

    # Striped cream/ochre decorative pillows nestled along the banquette seats (primary.jpg!)
    pillow_spots = [
        (3, 3), (6, 3), (7, 3), (10, 3),
        (3, 4), (10, 4),
        (2, 8), (11, 8),
    ]
    for px, pz in pillow_spots:
        sim.set_block(px, 2, pz, "white_carpet" if (px + pz) % 2 == 0 else "light_gray_carpet")

    # ── 6. Intimate Cocktail Tables, Low Dark/Slate Armchairs & Central Cognac Ottoman ──
    tables = [
        (4, 5),   # inner-left cocktail table
        (9, 5),   # inner-right cocktail table
        (3, 7),   # foreground-left cocktail table
        (10, 7),  # foreground-right cocktail table
    ]
    # Center-back small marble cocktail table with glowing amber candle
    sim.set_block(6, 1, 4, "smooth_quartz_slab[type=top]")
    sim.set_block(7, 1, 4, "smooth_quartz_slab[type=top]")
    sim.set_block(6, 2, 4, "orange_candle[candles=2,lit=true]")
    sim.set_block(7, 2, 4, "orange_candle[candles=1,lit=true]")

    # Glowing amber votive candles on the 4 side cocktail tables
    for tx, tz in tables:
        sim.set_block(tx, 1, tz, "polished_diorite_slab[type=top]")
        sim.set_block(tx, 2, tz, "orange_candle[candles=1,lit=true]")

    # Iconic Center Cognac-Orange Leather Ribbed Ottoman (sleek 1-block-wide dead-center drum!)
    sim.set_block(6, 1, 8, "orange_terracotta")
    sim.set_block(7, 1, 8, "orange_terracotta")
    sim.set_block(6, 2, 8, "orange_carpet")
    sim.set_block(7, 2, 8, "orange_carpet")

    # Two Inner Low Dark-Wood & Slate-Green Velvet Lounge Armchairs (y = 1 ONLY — never blocking banquette!)
    for cx in (5, 8):
        sim.set_block(cx, 1, 8, "cyan_terracotta")
        sim.set_block(cx, 1, 9, "dark_oak_trapdoor[facing=north,half=bottom,open=true]")
        sim.set_block(cx, 2, 8, "gray_carpet")

    # Two Outer Foreground Low Lounge Armchairs framing left & right bottom corners of primary.jpg!
    for cx in (2, 11):
        sim.set_block(cx, 1, 10, "cyan_terracotta")
        sim.set_block(cx, 1, 11, "dark_oak_trapdoor[facing=north,half=bottom,open=true]")
        sim.set_block(cx, 2, 10, "gray_carpet")

    # Subtle warm ambient floor/entry lighting near South doorway so back of room is richly lit too
    sim.set_block(5, 6, 14, "lantern[hanging=true]")
    sim.set_block(10, 6, 14, "lantern[hanging=true]")

    # Exact centered canonical reference camera aligned to alcove center x = 7.2 looking straight North (-Z)
    canonical_cam = {
        "name": "01_reference_aligned",
        "pos": [7.2, 2.85, 13.8],
        "target": [7.2, 2.75, 1.0],
        "fov": 72.0,
    }

    return {
        "spawn": [7, 1, 13],
        "look_at": [7.0, 2.95, 1.0],
        "canonical_camera": canonical_cam,
    }


def check_lounge_navigability(sim: ValidatedVoxelSimulator, spawn: tuple[int, int, int]) -> dict[str, Any]:
    """Verify lounge floor navigability via 2-block-headroom BFS from spawn."""
    standable: set[tuple[int, int, int]] = set()
    for x in range(1, 15):
        for z in range(1, 15):
            if sim.is_standable(x, 1, z):
                standable.add((x, 1, z))

    reachable: set[tuple[int, int, int]] = set()
    if spawn in standable:
        reachable.add(spawn)
        q = deque([spawn])
        while q:
            cx, cy, cz = q.popleft()
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cx + dx, cy, cz + dz)
                if nxt in standable and nxt not in reachable:
                    reachable.add(nxt)
                    q.append(nxt)

    return {
        "spawn_valid": spawn in standable,
        "standable_cells": len(standable),
        "reachable_cells": len(reachable),
        "coverage_pct": round(100.0 * len(reachable) / max(1, len(standable)), 2),
    }


def main() -> None:
    schema = load_block_schema()
    bounds = Bounds(min_x=0, max_x=15, min_y=0, max_y=8, min_z=0, max_z=15)
    sim = ValidatedVoxelSimulator(bounds=bounds, max_blocks=4096, schema=schema)

    meta = build_easy_lounge(sim)
    nav = check_lounge_navigability(sim, tuple(meta["spawn"]))

    full_schem = OUT_DIR / "reconstruction.schem"
    cutaway_schem = OUT_DIR / "reconstruction_cutaway.schem"
    sim.export_sponge_schem_v2(full_schem)
    sim.export_sponge_schem_v2(cutaway_schem, max_y_clip=6)

    report = {
        "task_id": "art_deco_easy_lounge",
        "title": "Wood-Paneled Geometric Art Deco Cocktail Lounge",
        "bounds": {
            "min_x": bounds.min_x, "max_x": bounds.max_x,
            "min_y": bounds.min_y, "max_y": bounds.max_y,
            "min_z": bounds.min_z, "max_z": bounds.max_z,
        },
        "blocks_placed": len(sim.blocks),
        "violations": sim.violations,
        "submission": {
            "spawn": meta["spawn"],
            "look_at": meta["look_at"],
            "canonical_camera": meta["canonical_camera"],
        },
        "navigability": nav,
        "min_occupied": sim.min_occupied(),
    }
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
