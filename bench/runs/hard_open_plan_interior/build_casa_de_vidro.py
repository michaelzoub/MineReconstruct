"""Procedural 3D Minecraft reconstruction of Casa de Vidro (bauhaus_hard_open_plan_interior).

Constructs Lina Bo Bardi's 1951 Casa de Vidro (São Paulo) using fundamental voxel
primitives with explicit Minecraft 1.20.4 block states:
- Lower shaded pilotis undercroft with flagstone path, lush garden & slender teal columns
- Cantilevered open-riser dark-steel modernist staircase with mid-landing & handrails
- Upper glazed open-plan pavilion with crisp white slab fascia/soffit, continuous pale-blue
  mosaic tile floor, floor-to-ceiling connected glass curtain walls on 3+ sides, slim dark
  mullions, and gathered full-height pale linen drapery
- Slender teal-slate structural columns continuing from pilotis through the gallery
- Iconic Lina Bo Bardi glass display vitrines (with checkered plinths & suspended art),
  transparent display table, geometric mosaic coffee table, mirrored orb pedestal, antique
  roll-top desk, carved wooden chest, white gallery core wall with portrait & armoire
- Glazed courtyard tree cutout + lush multi-layered Atlantic Forest canopy outside windows
"""

from __future__ import annotations

import json
import math
import random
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


def build_casa_de_vidro(sim: ValidatedVoxelSimulator) -> dict[str, Any]:
    """Build Casa de Vidro inside bounds [0..35, 0..15, 0..33]."""
    rng = random.Random(1951)

    # Pavilion footprint: x in [6..29] (width 24), z in [6..27] (length 22), y in [0..11]
    PX1, PX2 = 6, 29
    PZ1, PZ2 = 6, 27
    SOFFIT_Y = 5   # crisp white concrete underside of floating pavilion (4 blocks clear pilotis!)
    FLOOR_Y = 6    # continuous pale blue mosaic tile floor + crisp white exterior fascia ring
    CEIL_Y = 11    # crisp white flat modernist roof/ceiling

    # ── 1. Ground Terrain & Flagstone Garden Path (y = 0) ──
    for x in range(sim.bounds.min_x, sim.bounds.max_x + 1):
        for z in range(sim.bounds.min_z, sim.bounds.max_z + 1):
            in_shadow = (PX1 - 1 <= x <= PX2 + 1) and (PZ1 - 1 <= z <= PZ2 + 1)
            if in_shadow:
                r = rng.random()
                mat = "moss_block" if r < 0.48 else ("rooted_dirt" if r < 0.74 else "grass_block")
            else:
                mat = "grass_block" if rng.random() < 0.72 else "moss_block"
            sim.set_block(x, 0, z, mat)

    # Winding flagstone path under pilotis leading to the cantilevered staircase
    path_points: set[tuple[int, int]] = set()
    for z in range(24, 34):
        for x in range(12, 16):
            path_points.add((x, z))
    for x in range(11, 24):
        for z in range(19, 26):
            if (x - 17) ** 2 / 42.0 + (z - 22) ** 2 / 14.0 <= 1.05:
                path_points.add((x, z))
    for z in range(10, 21):
        cx = int(round(16 + 2.0 * math.sin(z * 0.35)))
        for dx in (-1, 0, 1):
            path_points.add((cx + dx, z))

    flagstones = [
        "stone", "andesite", "polished_andesite",
        "cobblestone", "mossy_cobblestone", "tuff",
    ]
    for (x, z) in path_points:
        if sim.bounds.contains(x, 0, z):
            sim.set_block(x, 0, z, rng.choice(flagstones))

    # Mossy garden edging boulders under pilotis
    rock_spots = [
        (10, 23), (11, 26), (17, 27), (20, 27), (22, 27),
        (9, 17), (10, 13), (24, 21), (25, 18), (19, 13), (13, 11),
    ]
    for rx, rz in rock_spots:
        if (rx, rz) not in path_points:
            sim.set_block(
                rx, 1, rz,
                rng.choice(["mossy_cobblestone_slab[type=bottom]", "andesite_slab[type=bottom]"]),
            )

    # Lush shaded tropical ferns & garden undergrowth around pilotis
    for x in range(2, 34):
        for z in range(2, 32):
            if (x, z) in path_points:
                continue
            if 12 <= x <= 26 and 21 <= z <= 27:
                continue
            if sim.get_block(x, 1, z) != "minecraft:air":
                continue
            ground = base_block_name(sim.get_block(x, 0, z))
            if ground not in ("grass_block", "moss_block", "rooted_dirt"):
                continue
            r = rng.random()
            if r < 0.17:
                sim.set_block(x, 1, z, "fern")
            elif r < 0.23:
                sim.set_block(x, 1, z, "azalea")
            elif r < 0.26:
                sim.set_block(x, 1, z, "flowering_azalea")
            elif r < 0.34:
                sim.set_block(x, 1, z, "moss_carpet")

    # ── 2. Elevated Pavilion Floor Slab (White Soffit y=5 + Continuous Pale Blue Mosaic Floor y=6) ──
    sim.fill(PX1, SOFFIT_Y, PZ1, PX2, SOFFIT_Y, PZ2, "white_concrete")

    # Continuous, calm pale ice-blue mosaic tile floor across the interior (no loud checker pattern!)
    sim.fill(PX1 + 1, FLOOR_Y, PZ1 + 1, PX2 - 1, FLOOR_Y, PZ2 - 1, "light_blue_concrete_powder")

    # Crisp white modernist slab fascia along the outer perimeter ring at both SOFFIT_Y and FLOOR_Y
    for x in range(PX1, PX2 + 1):
        sim.set_block(x, SOFFIT_Y, PZ1, "smooth_quartz")
        sim.set_block(x, SOFFIT_Y, PZ2, "smooth_quartz")
        sim.set_block(x, FLOOR_Y, PZ1, "white_concrete")
        sim.set_block(x, FLOOR_Y, PZ2, "white_concrete")
    for z in range(PZ1, PZ2 + 1):
        sim.set_block(PX1, SOFFIT_Y, z, "smooth_quartz")
        sim.set_block(PX2, SOFFIT_Y, z, "smooth_quartz")
        sim.set_block(PX1, FLOOR_Y, z, "white_concrete")
        sim.set_block(PX2, FLOOR_Y, z, "white_concrete")

    # ── 3. Central East Courtyard Tree Void (x=26..29, z=15..18) ──
    CY_X1, CY_X2 = 26, 29
    CY_Z1, CY_Z2 = 15, 18
    sim.fill(CY_X1, SOFFIT_Y, CY_Z1, CY_X2, FLOOR_Y, CY_Z2, "air")
    for z in range(CY_Z1 - 1, CY_Z2 + 2):
        sim.set_block(CY_X1 - 1, SOFFIT_Y, z, "smooth_quartz")
        sim.set_block(CY_X1 - 1, FLOOR_Y, z, "white_concrete")
    for x in range(CY_X1, CY_X2 + 1):
        sim.set_block(x, SOFFIT_Y, CY_Z1 - 1, "smooth_quartz")
        sim.set_block(x, SOFFIT_Y, CY_Z2 + 1, "smooth_quartz")
        sim.set_block(x, FLOOR_Y, CY_Z1 - 1, "white_concrete")
        sim.set_block(x, FLOOR_Y, CY_Z2 + 1, "white_concrete")

    # ── 4. Crisp Flat White Roof/Ceiling Slab (y = 11) ──
    sim.fill(PX1, CEIL_Y, PZ1, PX2, CEIL_Y, PZ2, "white_concrete")
    sim.fill(CY_X1, CEIL_Y, CY_Z1, CY_X2, CEIL_Y, CY_Z2, "air")
    for x in range(PX1, PX2 + 1):
        sim.set_block(x, CEIL_Y, PZ1, "smooth_quartz")
        sim.set_block(x, CEIL_Y, PZ2, "smooth_quartz")
    for z in range(PZ1, PZ2 + 1):
        sim.set_block(PX1, CEIL_Y, z, "smooth_quartz")
        sim.set_block(PX2, CEIL_Y, z, "smooth_quartz")

    # Subtle flush modern ceiling lighting grid (soft daylight ambiance)
    for lx in (10, 17, 23):
        for lz in (10, 16, 22):
            if not (CY_X1 - 1 <= lx <= CY_X2 and CY_Z1 - 1 <= lz <= CY_Z2):
                sim.set_block(lx, CEIL_Y, lz, "pearlescent_froglight")

    # ── 5. Slender Teal-Slate Structural Columns (Pilotis y=1..4 + Interior y=7..10) ──
    # Explicit `up=true` state ensures crisp 0.5-block-wide slender blue-teal columns everywhere!
    COLUMN_STATE = "prismarine_wall[up=true]"
    interior_columns = [
        (11, 10), (11, 16), (11, 22),
        (23, 16), (23, 22),
    ]
    pilotis_only = [
        (7, 7), (7, 17), (7, 26),
        (23, 10), (28, 7), (28, 26),
        (17, 7), (14, 26),
    ]
    for cx, cz in interior_columns:
        sim.fill(cx, 1, cz, cx, SOFFIT_Y - 1, cz, COLUMN_STATE)
        sim.fill(cx, FLOOR_Y + 1, cz, cx, CEIL_Y - 1, cz, COLUMN_STATE)
    for cx, cz in pilotis_only:
        sim.fill(cx, 1, cz, cx, SOFFIT_Y - 1, cz, COLUMN_STATE)

    # ── 6. Floor-to-Ceiling Connected Glass Curtain Walls & Slim Dark Mullions (y = 7..10) ──
    # Explicit north/south/east/west states on every pane & bar so glazing is continuous and razor-sharp!
    def place_ns_glazing(x: int, z: int, is_mullion: bool, connect_n: bool = True, connect_s: bool = True) -> None:
        props = f"north={'true' if connect_n else 'false'},south={'true' if connect_s else 'false'}"
        for y in range(FLOOR_Y + 1, CEIL_Y):
            if is_mullion:
                sim.set_block(x, y, z, f"iron_bars[{props}]")
            else:
                mat = "glass_pane" if y < CEIL_Y - 1 else "light_gray_stained_glass_pane"
                sim.set_block(x, y, z, f"{mat}[{props}]")

    def place_ew_glazing(x: int, z: int, is_mullion: bool, connect_e: bool = True, connect_w: bool = True) -> None:
        props = f"east={'true' if connect_e else 'false'},west={'true' if connect_w else 'false'}"
        for y in range(FLOOR_Y + 1, CEIL_Y):
            if is_mullion:
                sim.set_block(x, y, z, f"iron_bars[{props}]")
            else:
                mat = "glass_pane" if y < CEIL_Y - 1 else "light_gray_stained_glass_pane"
                sim.set_block(x, y, z, f"{mat}[{props}]")

    # Crisp dark corner steel posts at the 4 glass corners
    for cx, cz, cprops in [
        (PX1, PZ1, "east=true,south=true"),
        (PX1, PZ2, "east=true,north=true"),
        (PX2, PZ2, "west=true,north=true"),
    ]:
        for y in range(FLOOR_Y + 1, CEIL_Y):
            sim.set_block(cx, y, cz, f"iron_bars[{cprops}]")

    # West Curtain Wall (x = PX1, z = PZ1+1..PZ2-1)
    west_mullions = {11, 16, 21}
    for z in range(PZ1 + 1, PZ2):
        place_ns_glazing(PX1, z, z in west_mullions)

    # North Curtain Wall (z = PZ1, x = PX1+1..23)
    north_mullions = {11, 17, 23}
    for x in range(PX1 + 1, 24):
        place_ew_glazing(x, PZ1, x in north_mullions)

    # East Curtain Wall (x = PX2, z = 20..PZ2-1)
    east_mullions = {23}
    for z in range(20, PZ2):
        place_ns_glazing(PX2, z, z in east_mullions)
    for y in range(FLOOR_Y + 1, CEIL_Y):
        sim.set_block(PX2, y, 19, "iron_bars[west=true,south=true]")

    # Glazed interior enclosure wrapping the East Courtyard Tree Cutout!
    for y in range(FLOOR_Y + 1, CEIL_Y):
        sim.set_block(CY_X1 - 1, y, CY_Z1 - 1, "iron_bars[east=true,south=true]")
        sim.set_block(CY_X1 - 1, y, CY_Z2 + 1, "iron_bars[east=true,north=true]")
        sim.set_block(PX2, y, CY_Z1 - 1, "iron_bars[west=true,north=true]")
    for z in range(CY_Z1, CY_Z2 + 1):
        place_ns_glazing(CY_X1 - 1, z, False)
    for x in range(CY_X1, PX2):
        place_ew_glazing(x, CY_Z1 - 1, False)
        place_ew_glazing(x, CY_Z2 + 1, False)

    # South Curtain Wall (z = PZ2, x = PX1+1..PX2-1)
    south_mullions = {11, 17, 23}
    for x in range(PX1 + 1, PX2):
        place_ew_glazing(x, PZ2, x in south_mullions)

    # ── 7. White Plaster Interior Service Core (North-East corner, x=24..29, z=6..12) ──
    sim.fill(24, FLOOR_Y + 1, PZ1, 24, CEIL_Y - 1, 12, "white_concrete")
    sim.fill(24, FLOOR_Y + 1, PZ1, PX2, CEIL_Y - 1, PZ1, "white_concrete")
    sim.fill(PX2, FLOOR_Y + 1, PZ1, PX2, CEIL_Y - 1, 12, "white_concrete")
    sim.fill(24, FLOOR_Y + 1, 12, PX2, CEIL_Y - 1, 12, "white_concrete")
    # Clean corner pier (primary.jpg right-rear)
    sim.fill(23, FLOOR_Y + 1, 12, 23, CEIL_Y - 1, 12, "white_concrete")
    # Minimal doorway into the service study/library alcove (x=25..26, z=12)
    sim.fill(25, FLOOR_Y + 1, 12, 26, FLOOR_Y + 2, 12, "air")
    sim.set_block(26, CEIL_Y, 9, "pearlescent_froglight")
    sim.fill(28, FLOOR_Y + 1, 7, 28, FLOOR_Y + 3, 10, "bookshelf")
    sim.set_block(26, FLOOR_Y + 1, 7, "birch_slab[type=top]")
    sim.set_block(27, FLOOR_Y + 1, 7, "birch_slab[type=top]")

    # ── 8. Full-Height Pale Linen Drapery Curtains (y = 7..10) ──
    # Explicit `up=true` sandstone_wall creates crisp fluted vertical linen curtain pleats!
    CURTAIN_STATE = "sandstone_wall[up=true]"
    curtain_columns = [
        # West curtain wall rhythmic gathered drapes (primary.jpg left wall!)
        (PX1 + 1, 11), (PX1 + 1, 16), (PX1 + 1, 21), (PX1 + 1, 22),
        # North-East corner wide gathered drape (primary.jpg back right!)
        (21, PZ1 + 1), (22, PZ1 + 1),
        # East glass window drapes framing right facade (primary.jpg right edge!)
        (PX2 - 1, 20), (PX2 - 1, 26),
        # South-West corner drapery
        (PX1 + 1, PZ2 - 1),
    ]
    for cx, cz in curtain_columns:
        for y in range(FLOOR_Y + 1, CEIL_Y):
            sim.set_block(cx, y, cz, CURTAIN_STATE)

    # ── 9. Cantilevered Open-Riser Modernist Staircase (perspective_3.jpg) ──
    # Connects shaded pilotis garden (y=1) up to main glazed pavilion floor (standing y=7)!
    sim.fill(18, SOFFIT_Y, 24, 25, FLOOR_Y, 25, "air")
    stair_treads = [
        (14, 1, "bottom"),   # top 1.5
        (15, 1, "top"),      # top 2.0
        (16, 2, "bottom"),   # top 2.5
        (17, 2, "top"),      # top 3.0
        # Cantilevered mid-landing platform
        (18, 3, "bottom"),   # top 3.5
        (19, 3, "bottom"),   # top 3.5
        # Upper cantilevered flight rising cleanly into pavilion
        (20, 3, "top"),      # top 4.0
        (21, 4, "bottom"),   # top 4.5
        (22, 4, "top"),      # top 5.0
        (23, 5, "bottom"),   # top 5.5
        (24, 5, "top"),      # top 6.0
        (25, 6, "bottom"),   # top 6.5 -> steps onto FLOOR_Y=6 at x=26!
    ]
    for sx, sy, stype in stair_treads:
        for sz in (24, 25):
            top_clear = CEIL_Y - 1 if sx >= 18 else SOFFIT_Y - 1
            for cy in range(sy, top_clear + 1):
                sim.set_block(sx, cy, sz, "air")
            sim.set_block(sx, sy, sz, f"polished_blackstone_slab[type={stype}]")

    # Slender dark steel support struts beneath the cantilevered mid-landing (matching perspective_3.jpg!)
    for lx in (18, 19):
        for ly in (1, 2):
            sim.set_block(lx, ly, 24, "deepslate_tile_wall[up=true]")
            sim.set_block(lx, ly, 25, "deepslate_tile_wall[up=true]")

    # Minimalist black steel handrails flanking the mid-landing & lower flight (explicit connections!)
    for rx, ry in [(16, 3), (17, 3), (18, 4), (19, 4)]:
        sim.set_block(rx, ry, 23, "iron_bars[east=true,west=true]")
        sim.set_block(rx, ry, 26, "iron_bars[east=true,west=true]")
    # Crisp connected minimalist glass/steel balustrade around the upper stairwell opening at y=7
    for bx in range(18, 25):
        sim.set_block(bx, FLOOR_Y + 1, 23, "glass_pane[east=true,west=true]")
        sim.set_block(bx, FLOOR_Y + 1, 26, "glass_pane[east=true,west=true]")
    for bz in (24, 25):
        sim.set_block(17, FLOOR_Y + 1, bz, "glass_pane[north=true,south=true]")
    sim.set_block(17, FLOOR_Y + 1, 23, "iron_bars[east=true,south=true]")
    sim.set_block(17, FLOOR_Y + 1, 26, "iron_bars[east=true,north=true]")
    sim.set_block(25, FLOOR_Y + 1, 23, "iron_bars[west=true]")
    sim.set_block(25, FLOOR_Y + 1, 26, "iron_bars[west=true]")

    # ── 10. Signature Lina Bo Bardi Furniture & Glass Display Vitrines (y = 7..9) ──

    # 10a. Foreground-Left Geometric Mosaic Coffee Table (primary.jpg foreground left)
    # Placed at x=9..12, z=23..24 cleanly in front of column (11, 22) with zero intersection!
    for tx in range(9, 13):
        for tz in range(23, 25):
            if tx in (9, 12):
                sim.set_block(tx, FLOOR_Y + 1, tz, "smooth_quartz_slab[type=top]")
            else:
                sim.set_block(tx, FLOOR_Y + 1, tz, "sandstone_slab[type=top]")
    sim.set_block(10, FLOOR_Y + 2, 23, "heavy_weighted_pressure_plate")
    sim.set_block(11, FLOOR_Y + 2, 23, "heavy_weighted_pressure_plate")
    sim.set_block(10, FLOOR_Y + 2, 24, "light_gray_carpet")
    sim.set_block(11, FLOOR_Y + 2, 24, "white_carpet")

    # 10b. Mirrored Silver Orb on Crystal Pedestal & Patterned Table (perspective_2.jpg foreground right)
    sim.set_block(13, FLOOR_Y + 1, 26, "smooth_quartz_slab[type=top]")
    sim.set_block(14, FLOOR_Y + 1, 26, "sandstone_slab[type=top]")
    sim.set_block(15, FLOOR_Y + 1, 26, "smooth_quartz_slab[type=top]")
    sim.set_block(13, FLOOR_Y + 2, 26, "brown_carpet")
    sim.set_block(15, FLOOR_Y + 2, 26, "white_carpet")
    sim.set_block(14, FLOOR_Y + 2, 26, "end_rod[facing=up]")
    sim.set_block(14, FLOOR_Y + 3, 26, "iron_block")

    # 10c. Antique Warm-Oak Roll-Top Secretary Desk (primary.jpg mid-left near West window)
    sim.set_block(8, FLOOR_Y + 1, 17, "oak_planks")
    sim.set_block(8, FLOOR_Y + 1, 18, "oak_planks")
    sim.set_block(9, FLOOR_Y + 1, 17, "oak_stairs[facing=west,half=top]")
    sim.set_block(9, FLOOR_Y + 1, 18, "oak_stairs[facing=west,half=top]")
    sim.set_block(8, FLOOR_Y + 2, 17, "oak_stairs[facing=west,half=bottom]")
    sim.set_block(8, FLOOR_Y + 2, 18, "oak_stairs[facing=west,half=bottom]")
    sim.set_block(9, FLOOR_Y + 2, 17, "spruce_trapdoor[facing=east,half=bottom,open=false]")
    sim.set_block(9, FLOOR_Y + 2, 18, "spruce_trapdoor[facing=east,half=bottom,open=false]")

    # 10d. Hero Foreground-Right Tall Glass Display Vitrine with Black-and-White Checkered Plinth
    # (primary.jpg right foreground & perspective_2.jpg right/center)
    for vx in (19, 20):
        for vz in range(17, 21):
            is_black = (vx + vz) % 2 == 0
            sim.set_block(
                vx, FLOOR_Y + 1, vz,
                "polished_blackstone_slab[type=bottom]" if is_black else "smooth_quartz_slab[type=bottom]",
            )
            if vz in (17, 20):
                sim.set_block(vx, FLOOR_Y + 2, vz, "light_blue_stained_glass")
                sim.set_block(vx, FLOOR_Y + 3, vz, "light_blue_stained_glass")
            elif vz == 18:
                sim.set_block(vx, FLOOR_Y + 2, vz, "glass")
                sim.set_block(vx, FLOOR_Y + 3, vz, "moss_block" if vx == 19 else "calcite")
            else:
                sim.set_block(vx, FLOOR_Y + 2, vz, "glass")
                sim.set_block(vx, FLOOR_Y + 3, vz, "light_blue_stained_glass")

    # 10e. Mid-Gallery Narrow Transparent Acrylic/Glass Display Table (primary.jpg mid-right & perspective_2.jpg mid-left)
    for vz in range(13, 17):
        props = "north=true,south=true"
        if vz == 13:
            props = "south=true"
        elif vz == 16:
            props = "north=true"
        sim.set_block(16, FLOOR_Y + 1, vz, f"iron_bars[{props}]")
        sim.set_block(16, FLOOR_Y + 2, vz, "glass")
    sim.set_block(16, FLOOR_Y + 3, 14, "flower_pot")
    sim.set_block(16, FLOOR_Y + 3, 15, "white_candle[candles=2,lit=false]")

    # 10f. Two Upright Crystal-Easel Artwork Vitrines in the Back Hall (connected glass supports!)
    # Easel 1: x=12..13, z=11
    sim.set_block(12, FLOOR_Y + 1, 11, "polished_blackstone_slab[type=bottom]")
    sim.set_block(13, FLOOR_Y + 1, 11, "smooth_quartz_slab[type=bottom]")
    sim.set_block(12, FLOOR_Y + 2, 11, "light_blue_stained_glass")
    sim.set_block(13, FLOOR_Y + 2, 11, "light_blue_stained_glass")
    sim.set_block(12, FLOOR_Y + 3, 11, "moss_block")
    sim.set_block(13, FLOOR_Y + 3, 11, "green_terracotta")

    # Easel 2: x=17..18, z=9
    sim.set_block(17, FLOOR_Y + 1, 9, "smooth_quartz_slab[type=bottom]")
    sim.set_block(18, FLOOR_Y + 1, 9, "polished_blackstone_slab[type=bottom]")
    sim.set_block(17, FLOOR_Y + 2, 9, "light_blue_stained_glass")
    sim.set_block(18, FLOOR_Y + 2, 9, "light_blue_stained_glass")
    sim.set_block(17, FLOOR_Y + 3, 9, "calcite")
    sim.set_block(18, FLOOR_Y + 3, 9, "moss_block")

    # 10g. Minimalist Gallery Bench & Dark Standing Sculpture near North Window (primary.jpg far left)
    for bx in range(13, 17):
        sim.set_block(bx, FLOOR_Y + 1, 7, "birch_slab[type=top]")
    sim.set_block(9, FLOOR_Y + 1, 8, "polished_blackstone_slab[type=bottom]")
    sim.set_block(9, FLOOR_Y + 2, 8, "deepslate_brick_wall[up=true]")
    sim.set_block(9, FLOOR_Y + 3, 8, "wither_skeleton_skull[rotation=0]")

    # 10h. Ornate Carved Dark-Wood Chest / Cassone beneath East Window (primary.jpg far right)
    for cz in range(21, 24):
        sim.set_block(27, FLOOR_Y + 1, cz, "dark_oak_planks")
        sim.set_block(27, FLOOR_Y + 2, cz, "dark_oak_slab[type=bottom]")
        sim.set_block(26, FLOOR_Y + 1, cz, "dark_oak_trapdoor[facing=west,half=bottom,open=true]")

    # 10i. Tall Antique Dark-Wood Armoire & Framed Portrait on White Core Wall (perspective_2.jpg left-rear)
    for az in (7, 8):
        sim.set_block(23, FLOOR_Y + 1, az, "dark_oak_planks")
        sim.set_block(23, FLOOR_Y + 2, az, "dark_oak_planks")
        sim.set_block(23, FLOOR_Y + 3, az, "dark_oak_slab[type=bottom]")
    sim.set_block(23, FLOOR_Y + 4, 7, "flower_pot")
    # Framed portrait recessed cleanly on white plaster core wall
    sim.set_block(24, FLOOR_Y + 2, 9, "dark_oak_planks")
    sim.set_block(24, FLOOR_Y + 2, 10, "terracotta")
    sim.set_block(24, FLOOR_Y + 2, 11, "dark_oak_planks")
    sim.set_block(24, FLOOR_Y + 3, 9, "dark_oak_planks")
    sim.set_block(24, FLOOR_Y + 3, 10, "smooth_sandstone")
    sim.set_block(24, FLOOR_Y + 3, 11, "dark_oak_planks")

    # ── 11. Courtyard Tree & Organic Layered Atlantic Forest Canopy ──
    def build_organic_tree(
        tx: int,
        tz: int,
        trunk_h: int,
        canopy_r: int,
        wood: str = "jungle_log",
        leaves: str = "jungle_leaves[persistent=true]",
        branch_dir: tuple[int, int] = (0, 0),
    ) -> None:
        # Organic trunk with subtle flare/lean
        for y in range(1, trunk_h + 1):
            bx = tx + (branch_dir[0] if y >= trunk_h - 2 else 0)
            bz = tz + (branch_dir[1] if y >= trunk_h - 2 else 0)
            if sim.bounds.contains(bx, y, bz) and not (PX1 <= bx <= PX2 and PZ1 <= bz <= PZ2 and SOFFIT_Y <= y <= CEIL_Y):
                sim.set_block(bx, y, bz, wood)
        # Rich multi-height mid & upper canopy so lush green leaves fill the glass window vistas!
        for tier_y, rad in ((trunk_h - 3, canopy_r), (trunk_h - 2, canopy_r + 1), (trunk_h - 1, canopy_r + 1), (trunk_h, canopy_r), (trunk_h + 1, max(1, canopy_r - 1))):
            for dx in range(-rad, rad + 1):
                for dz in range(-rad, rad + 1):
                    dist2 = dx * dx + dz * dz
                    if dist2 > rad * rad + 1:
                        continue
                    nx, nz = tx + dx, tz + dz
                    if not sim.bounds.contains(nx, tier_y, nz):
                        continue
                    # Never poke foliage inside the glazed pavilion interior!
                    if PX1 <= nx <= PX2 and PZ1 <= nz <= PZ2 and SOFFIT_Y <= tier_y <= CEIL_Y:
                        continue
                    if sim.get_block(nx, tier_y, nz) == "minecraft:air":
                        prob = 0.90 if dist2 < rad * rad else 0.58
                        if rng.random() < prob:
                            lmat = leaves if rng.random() < 0.72 else "azalea_leaves[persistent=true]"
                            sim.set_block(nx, tier_y, nz, lmat)

    # Iconic Courtyard Tree rising through East courtyard cutout (x=27..28, z=16..17)
    for y in range(1, 13):
        sim.set_block(27, y, 16, "dark_oak_log")
        if y <= 6:
            sim.set_block(28, y, 17, "dark_oak_log")
    for dy, y in enumerate(range(12, 16)):
        rad = 3 if dy in (0, 1) else 2
        for dx in range(-rad, rad + 1):
            for dz in range(-rad, rad + 1):
                if dx * dx + dz * dz <= rad * rad + 1:
                    nx, nz = 27 + dx, 16 + dz
                    if sim.bounds.contains(nx, y, nz) and sim.get_block(nx, y, nz) == "minecraft:air":
                        if rng.random() < 0.88:
                            sim.set_block(
                                nx, y, nz,
                                "oak_leaves[persistent=true]" if rng.random() < 0.7 else "flowering_azalea_leaves[persistent=true]",
                            )
    for lx, ly, lz in [(28, 8, 16), (28, 9, 17), (27, 9, 17), (26, 10, 16), (28, 10, 16), (27, 10, 17)]:
        if sim.get_block(lx, ly, lz) == "minecraft:air":
            sim.set_block(lx, ly, lz, "oak_leaves[persistent=true]")

    # Varied, asymmetrical Atlantic Forest trees framing West, North, and East glass facades!
    forest_trees = [
        # West forest canopy (rich dappled foliage visible through primary.jpg left curtain wall!)
        (2, 8, 12, 2, "jungle_log", "jungle_leaves[persistent=true]", (1, 0)),
        (3, 14, 13, 3, "oak_log", "oak_leaves[persistent=true]", (0, 1)),
        (2, 20, 11, 2, "jungle_log", "jungle_leaves[persistent=true]", (1, 0)),
        (3, 26, 13, 2, "oak_log", "oak_leaves[persistent=true]", (0, -1)),
        # North forest vista (lush treetops seen through primary.jpg far glass wall!)
        (8, 2, 13, 3, "oak_log", "oak_leaves[persistent=true]", (0, 1)),
        (14, 3, 11, 2, "jungle_log", "jungle_leaves[persistent=true]", (1, 0)),
        (20, 2, 13, 3, "oak_log", "oak_leaves[persistent=true]", (-1, 1)),
        (27, 2, 12, 2, "jungle_log", "jungle_leaves[persistent=true]", (0, 1)),
        # East forest garden (seen through right window & perspective_3.jpg!)
        (33, 10, 12, 2, "jungle_log", "jungle_leaves[persistent=true]", (-1, 0)),
        (32, 19, 13, 3, "oak_log", "oak_leaves[persistent=true]", (0, 1)),
        (33, 27, 11, 2, "jungle_log", "jungle_leaves[persistent=true]", (-1, 0)),
        # South-West approach tree
        (3, 31, 11, 2, "oak_log", "oak_leaves[persistent=true]", (1, -1)),
    ]
    for tx, tz, th, cr, wmat, lmat, bdir in forest_trees:
        build_organic_tree(tx, tz, th, cr, wood=wmat, leaves=lmat, branch_dir=bdir)

    return {
        "pavilion_bounds": {
            "min_x": PX1, "max_x": PX2,
            "min_y": 0, "max_y": CEIL_Y,
            "min_z": PZ1, "max_z": PZ2,
        },
        "spawn": [11, 7, 26],
        "look_at": [17.0, 8.3, 11.0],
        "garden_spawn": [13, 1, 25],
    }


def check_pavilion_navigability(
    sim: ValidatedVoxelSimulator,
    upper_spawn: tuple[int, int, int],
    garden_spawn: tuple[int, int, int],
) -> dict[str, Any]:
    """Verify full-pavilion navigability including slab-step stair connectivity between garden & gallery."""
    def surface_top(x: int, y: int, z: int) -> float | None:
        st = sim.get_block(x, y, z)
        name = base_block_name(st)
        if sim.is_passable(x, y, z):
            return None
        if name.endswith("_slab"):
            return y + 0.5 if "type=bottom" in st else y + 1.0
        if name.endswith("_wall") or name.endswith("_fence") or name == "iron_bars" or name.endswith("_pane"):
            return None
        return y + 1.0

    def cell_has_headroom(x: int, y_foot_float: float, z: int) -> bool:
        y_lo = int(math.floor(y_foot_float + 1e-4))
        y_hi = int(math.floor(y_foot_float + 1.79))
        for cy in range(y_lo, y_hi + 1):
            if not sim.bounds.contains(x, cy, z):
                return False
            st = sim.get_block(x, cy, z)
            if cy == y_lo and base_block_name(st).endswith("_slab") and "type=bottom" in st and abs(y_foot_float - (cy + 0.5)) < 0.05:
                continue
            if not sim.is_passable(x, cy, z):
                return False
        return True

    nodes: dict[tuple[int, int, int], float] = {}
    for x in range(7, 29):
        for z in range(7, 27):
            for y in range(0, 10):
                top = surface_top(x, y, z)
                if top is None:
                    continue
                if cell_has_headroom(x, top, z):
                    nodes[(x, int(math.floor(top)), z)] = top

    def bfs_from(start: tuple[int, int, int]) -> set[tuple[int, int, int]]:
        if start not in nodes:
            return set()
        vis = {start}
        q = deque([start])
        while q:
            cx, cy, cz = q.popleft()
            ch = nodes[(cx, cy, cz)]
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = cx + dx, cz + dz
                for ny in range(cy - 2, cy + 2):
                    nxt = (nx, ny, nz)
                    if nxt in vis or nxt not in nodes:
                        continue
                    nh = nodes[nxt]
                    dh = nh - ch
                    if -2.5 <= dh <= 1.1:
                        if dh > 0.6 and not cell_has_headroom(cx, ch + 0.6, cz):
                            continue
                        vis.add(nxt)
                        q.append(nxt)
        return vis

    reach_upper = bfs_from(upper_spawn)
    reach_garden = bfs_from(garden_spawn)
    upper_cells = {n for n in nodes if n[1] == 7}
    upper_reachable = reach_upper & upper_cells
    stair_connected = garden_spawn in reach_upper and upper_spawn in reach_garden

    return {
        "upper_spawn_valid": upper_spawn in nodes,
        "garden_spawn_valid": garden_spawn in nodes,
        "stair_connects_levels": stair_connected,
        "upper_pavilion_standable_cells": len(upper_cells),
        "upper_pavilion_reachable_cells": len(upper_reachable),
        "upper_pavilion_coverage_pct": round(100.0 * len(upper_reachable) / max(1, len(upper_cells)), 2),
        "total_reachable_across_both_levels": len(reach_upper),
    }


def main() -> None:
    schema = load_block_schema()
    bounds = Bounds(min_x=0, max_x=35, min_y=0, max_y=15, min_z=0, max_z=33)
    sim = ValidatedVoxelSimulator(bounds=bounds, max_blocks=16000, schema=schema)

    meta = build_casa_de_vidro(sim)
    nav = check_pavilion_navigability(
        sim,
        tuple(meta["spawn"]),
        tuple(meta["garden_spawn"]),
    )

    full_schem = OUT_DIR / "reconstruction.schem"
    cutaway_schem = OUT_DIR / "reconstruction_cutaway.schem"
    sim.export_sponge_schem_v2(full_schem)
    sim.export_sponge_schem_v2(cutaway_schem, max_y_clip=10)

    report = {
        "task_id": "bauhaus_hard_open_plan_interior",
        "title": "Casa de Vidro Open-Plan Modernist Pavilion (Lina Bo Bardi)",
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
            "garden_spawn": meta["garden_spawn"],
        },
        "navigability": nav,
        "min_occupied": sim.min_occupied(),
        "min_occupied_cutaway": sim.min_occupied(max_y_clip=10),
    }
    (OUT_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
