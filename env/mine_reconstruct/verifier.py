"""Minecraft-accurate deterministic verification and player movement graph BFS.

Operates exclusively on a frozen immutable `WorldSnapshot` (never agent-controlled):
1. Strict bounds, block-budget, material palette, and Minecraft 1.20.4 block-state checks.
2. Multi-block integrity (`*_door` lower/upper, `*_bed` foot/head) and support/attachment checks.
3. Minecraft-accurate player collision geometry (`0.6 x 1.8 x 0.6` AABB):
   - Full solid blocks, bottom/top/double slabs, carpets, snow layers, beds, lanterns,
     fences/walls (1.5m height — unjumpable), doors (operable wood vs locked iron),
     trapdoors (open/closed, top/bottom), oriented stairs (directional step-up/descent),
     glass panes / iron bars / small fixtures.
4. Directed player movement graph & BFS from canonical `spawn`:
   - Accurate standing elevation `h_surf` and headroom across `y`, `y+1`, `y+2`.
   - Cardinal walk / step-up (`0 <= Δh <= 0.6`), including directional stair traversal.
   - Cardinal jump step-up (`0.6 < Δh <= 1.25`) with jump-clearance headroom (`h_to + 1.8`).
   - Cardinal safe drop-down (`-3.0 <= Δh < 0`) with unobstructed descent column.
   - Diagonal movement requiring BOTH orthogonal intermediate columns unobstructed.
   - Interior vs roof/exterior cell classification + inaccessible connected components.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Mapping

from .world import (
    WorldConstraintError,
    WorldSnapshot,
    load_mc_1_20_4_schema,
    parse_block_state,
    validate_block_state,
)

# Real Minecraft Java Edition player hitbox dimensions (blocks)
PLAYER_WIDTH = 0.6
PLAYER_HALF_W = PLAYER_WIDTH / 2.0  # 0.3
PLAYER_HEIGHT = 1.8
STEP_HEIGHT = 0.6
MAX_JUMP_HEIGHT = 1.25
MAX_SAFE_DROP = 3.0
EPS = 1e-4

AABB = tuple[float, float, float, float, float, float]

_CARDINAL_DIRS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "south": (0, 1),
    "west": (-1, 0),
    "east": (1, 0),
}
_OPPOSITE_DIR: dict[str, str] = {
    "north": "south",
    "south": "north",
    "west": "east",
    "east": "west",
}


def aabb_intersects(a: AABB, b: AABB, eps: float = EPS) -> bool:
    """Return True if two 3D AABBs strictly overlap by more than `eps`."""
    return (
        a[0] + eps < b[3]
        and a[3] - eps > b[0]
        and a[1] + eps < b[4]
        and a[4] - eps > b[1]
        and a[2] + eps < b[5]
        and a[5] - eps > b[2]
    )


def _stair_step_boxes(facing: str, half: str, shape: str) -> list[AABB]:
    """Return accurate Minecraft collision AABBs for a stair block."""
    if half == "top":
        base: AABB = (0.0, 0.5, 0.0, 1.0, 1.0, 1.0)
        y0, y1 = 0.0, 0.5
    else:
        base = (0.0, 0.0, 0.0, 1.0, 0.5, 1.0)
        y0, y1 = 0.5, 1.0

    # High-side half-box for straight stair (facing = direction of ascent)
    half_box_by_facing: dict[str, AABB] = {
        "north": (0.0, y0, 0.0, 1.0, y1, 0.5),
        "south": (0.0, y0, 0.5, 1.0, y1, 1.0),
        "west": (0.0, y0, 0.0, 0.5, y1, 1.0),
        "east": (0.5, y0, 0.0, 1.0, y1, 1.0),
    }
    primary = half_box_by_facing.get(facing, half_box_by_facing["north"])
    if shape == "straight":
        return [base, primary]

    # Secondary perpendicular direction for inner/outer stair corners
    left_of = {"north": "west", "south": "east", "west": "south", "east": "north"}
    right_of = {"north": "east", "south": "west", "west": "north", "east": "south"}

    if shape == "inner_left":
        return [base, primary, half_box_by_facing[left_of.get(facing, "west")]]
    if shape == "inner_right":
        return [base, primary, half_box_by_facing[right_of.get(facing, "east")]]
    if shape in ("outer_left", "outer_right"):
        side_dir = left_of.get(facing, "west") if shape == "outer_left" else right_of.get(facing, "east")
        sec = half_box_by_facing[side_dir]
        # Intersection of primary and secondary half-boxes = outer quarter step
        inter: AABB = (
            max(primary[0], sec[0]),
            y0,
            max(primary[2], sec[2]),
            min(primary[3], sec[3]),
            y1,
            min(primary[5], sec[5]),
        )
        return [base, inter]
    return [base, primary]


def _door_leaf_box(facing: str, hinge: str, is_open: bool) -> AABB:
    """Return local AABB for a Minecraft door leaf (0.1875 thickness)."""
    t = 0.1875
    if not is_open:
        # Closed door sits on the opposite edge of `facing` (in MC, facing=north -> leaf on south edge z=[1-t, 1]?)
        # Actually in MC: facing=east means player facing east when placing -> leaf on west side (x=[0, t]).
        return {
            "east": (0.0, 0.0, 0.0, t, 1.0, 1.0),
            "west": (1.0 - t, 0.0, 0.0, 1.0, 1.0, 1.0),
            "south": (0.0, 0.0, 0.0, 1.0, 1.0, t),
            "north": (0.0, 0.0, 1.0 - t, 1.0, 1.0, 1.0),
        }.get(facing, (0.0, 0.0, 1.0 - t, 1.0, 1.0, 1.0))

    # Open door swings 90 deg onto hinge side
    if facing == "north":
        return (0.0, 0.0, 0.0, t, 1.0, 1.0) if hinge == "left" else (1.0 - t, 0.0, 0.0, 1.0, 1.0, 1.0)
    if facing == "south":
        return (1.0 - t, 0.0, 0.0, 1.0, 1.0, 1.0) if hinge == "left" else (0.0, 0.0, 0.0, t, 1.0, 1.0)
    if facing == "east":
        return (0.0, 0.0, 0.0, 1.0, 1.0, t) if hinge == "left" else (0.0, 0.0, 1.0 - t, 1.0, 1.0, 1.0)
    return (0.0, 0.0, 1.0 - t, 1.0, 1.0, 1.0) if hinge == "left" else (0.0, 0.0, 0.0, 1.0, 1.0, t)


def block_collision_boxes(
    state: str,
    *,
    schema: Mapping[str, dict[str, Any]] | None = None,
    allow_operable_doors: bool = True,
) -> list[AABB]:
    """Return Minecraft 1.20.4 local collision AABBs `(x0, y0, z0, x1, y1, z1)` for `state`."""
    name, props = parse_block_state(state)
    if name in ("air", "cave_air", "void_air"):
        return []

    blk_schema = schema if schema is not None else load_mc_1_20_4_schema()
    info = blk_schema.get(name)

    # Carpets: thin walkable layer (1/16 block)
    if name.endswith("_carpet") or name == "moss_carpet":
        return [(0.0, 0.0, 0.0, 1.0, 0.0625, 1.0)]

    # Snow layers
    if name == "snow":
        layers = int(props.get("layers", "1"))
        h = max(0.0, (layers - 1) * 0.125)
        return [(0.0, 0.0, 0.0, 1.0, h, 1.0)] if h > 0 else []

    # Empty bounding-box blocks from MC 1.20.4 schema (torches, signs, banners, flowers, etc.)
    if info is not None and info.get("boundingBox") == "empty":
        return []

    # Slabs
    if name.endswith("_slab"):
        slab_type = props.get("type", "bottom")
        if slab_type == "top":
            return [(0.0, 0.5, 0.0, 1.0, 1.0, 1.0)]
        if slab_type == "double":
            return [(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]
        return [(0.0, 0.0, 0.0, 1.0, 0.5, 1.0)]

    # Stairs
    if name.endswith("_stairs"):
        return _stair_step_boxes(
            facing=props.get("facing", "north"),
            half=props.get("half", "bottom"),
            shape=props.get("shape", "straight"),
        )

    # Doors: wooden doors are player-operable; closed iron doors are impassable!
    if name.endswith("_door"):
        is_iron = name == "iron_door"
        is_open = props.get("open", "false") == "true"
        if is_open:
            return []
        if not is_iron and allow_operable_doors:
            return []
        return [_door_leaf_box(props.get("facing", "north"), props.get("hinge", "left"), is_open=False)]

    # Trapdoors
    if name.endswith("_trapdoor"):
        is_open = props.get("open", "false") == "true"
        if is_open:
            # Open wooden trapdoor leaves >0.81m open passage; closed iron trapdoor is non-operable
            return [_door_leaf_box(props.get("facing", "north"), "left", is_open=False)]
        half = props.get("half", "bottom")
        if half == "top":
            return [(0.0, 0.8125, 0.0, 1.0, 1.0, 1.0)]
        return [(0.0, 0.0, 0.0, 1.0, 0.1875, 1.0)]

    # Fence gates
    if name.endswith("_fence_gate"):
        is_open = props.get("open", "false") == "true"
        if is_open or allow_operable_doors:
            return []
        return [(0.0, 0.0, 0.0, 1.0, 1.5, 1.0)]

    # Fences and walls: 1.5 blocks tall (cannot be jumped over!)
    if name.endswith("_fence") or name.endswith("_wall"):
        return [(0.25, 0.0, 0.25, 0.75, 1.5, 0.75)]

    # Lanterns
    if name in ("lantern", "soul_lantern"):
        if props.get("hanging", "false") == "true":
            return [(0.3125, 0.0625, 0.3125, 0.6875, 0.625, 0.6875)]
        return [(0.3125, 0.0, 0.3125, 0.6875, 0.5625, 0.6875)]

    # Beds (height 9/16 = 0.5625)
    if name.endswith("_bed"):
        return [(0.0, 0.0, 0.0, 1.0, 0.5625, 1.0)]

    # Glass panes & iron bars (thin barrier)
    if name.endswith("glass_pane") or name == "iron_bars":
        boxes: list[AABB] = [(0.4375, 0.0, 0.4375, 0.5625, 1.0, 0.5625)]
        if props.get("north") == "true":
            boxes.append((0.4375, 0.0, 0.0, 0.5625, 1.0, 0.5))
        if props.get("south") == "true":
            boxes.append((0.4375, 0.0, 0.5, 0.5625, 1.0, 1.0))
        if props.get("west") == "true":
            boxes.append((0.0, 0.0, 0.4375, 0.5, 1.0, 0.5625))
        if props.get("east") == "true":
            boxes.append((0.5, 0.0, 0.4375, 1.0, 1.0, 0.5625))
        return boxes

    # Chains & end rods (thin post)
    if name in ("chain", "end_rod"):
        return [(0.40625, 0.0, 0.40625, 0.59375, 1.0, 0.59375)]

    # Flower pots
    if name == "flower_pot" or name.startswith("potted_"):
        return [(0.3125, 0.0, 0.3125, 0.6875, 0.375, 0.6875)]

    # Campfire
    if name in ("campfire", "soul_campfire"):
        return [(0.0, 0.0, 0.0, 1.0, 0.4375, 1.0)]

    # Default full solid block
    return [(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)]


def world_collision_boxes_at(
    snapshot: WorldSnapshot,
    x: int,
    y: int,
    z: int,
    *,
    schema: Mapping[str, dict[str, Any]] | None = None,
    allow_operable_doors: bool = True,
) -> list[AABB]:
    """Return world-space collision AABBs for the block at `(x, y, z)`."""
    st = snapshot.get_block(x, y, z)
    if st == "minecraft:air":
        return []
    local = block_collision_boxes(st, schema=schema, allow_operable_doors=allow_operable_doors)
    return [(x + b[0], y + b[1], z + b[2], x + b[3], y + b[4], z + b[5]) for b in local]


def player_aabb_at(cx: float, y_foot: float, cz: float, height: float = PLAYER_HEIGHT) -> AABB:
    """Return world-space AABB for a player centered at `(cx, cz)` standing at `y_foot`."""
    return (
        cx - PLAYER_HALF_W,
        y_foot,
        cz - PLAYER_HALF_W,
        cx + PLAYER_HALF_W,
        y_foot + height,
        cz + PLAYER_HALF_W,
    )


def aabb_is_clear(
    snapshot: WorldSnapshot,
    box: AABB,
    *,
    schema: Mapping[str, dict[str, Any]] | None = None,
    allow_operable_doors: bool = True,
    collision_cache: Mapping[tuple[int, int, int], list[AABB]] | None = None,
) -> bool:
    """Return True iff `box` intersects ZERO solid block collision AABBs in `snapshot`."""
    import math

    x0 = math.floor(box[0] + EPS)
    x1 = math.floor(box[3] - EPS)
    # Check 1 block below box[1] as well because fences/walls extend +0.5 above their voxel!
    y0 = math.floor(box[1] + EPS) - 1
    y1 = math.floor(box[4] - EPS)
    z0 = math.floor(box[2] + EPS)
    z1 = math.floor(box[5] - EPS)

    if collision_cache is not None:
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    cboxes = collision_cache.get((bx, by, bz))
                    if cboxes:
                        for cbox in cboxes:
                            if aabb_intersects(box, cbox):
                                return False
        return True

    for bx in range(x0, x1 + 1):
        for by in range(y0, y1 + 1):
            for bz in range(z0, z1 + 1):
                for cbox in world_collision_boxes_at(
                    snapshot,
                    bx,
                    by,
                    bz,
                    schema=schema,
                    allow_operable_doors=allow_operable_doors,
                ):
                    if aabb_intersects(box, cbox):
                        return False
    return True


def _build_collision_cache(
    snapshot: WorldSnapshot,
    *,
    schema: Mapping[str, dict[str, Any]],
    allow_operable_doors: bool = True,
) -> dict[tuple[int, int, int], list[AABB]]:
    """Precompute world-space collision AABBs for all non-air blocks (O(|blocks|))."""
    local_cache: dict[str, list[AABB]] = {}
    world_boxes: dict[tuple[int, int, int], list[AABB]] = {}
    for pos, st in snapshot.blocks.items():
        local = local_cache.get(st)
        if local is None:
            local = block_collision_boxes(
                st, schema=schema, allow_operable_doors=allow_operable_doors
            )
            local_cache[st] = local
        if local:
            x, y, z = pos
            world_boxes[pos] = [
                (x + b[0], y + b[1], z + b[2], x + b[3], y + b[4], z + b[5])
                for b in local
            ]
    return world_boxes


def _is_support_block_solid(state: str, schema: Mapping[str, dict[str, Any]]) -> bool:
    name, props = parse_block_state(state)
    if name in ("air", "cave_air", "void_air"):
        return False
    if name.endswith("_carpet") or name == "moss_carpet":
        return False
    boxes = block_collision_boxes(state, schema=schema, allow_operable_doors=True)
    return len(boxes) > 0


def standing_surface_height(
    snapshot: WorldSnapshot,
    x: int,
    y: int,
    z: int,
    *,
    schema: Mapping[str, dict[str, Any]],
    collision_cache: Mapping[tuple[int, int, int], list[AABB]] | None = None,
) -> float | None:
    """Return the exact standing foot elevation `h_surf` for voxel node `(x, y, z)`, or None.

    Node `(x, y, z)` represents standing inside voxel `y` (resting either on top of a
    supporting block at `y-1`, or on a partial-height walkable block at `y` such as a
    carpet, bottom slab, bed, or bottom stair).
    """
    b = snapshot.bounds
    if not b.contains(x, y, z) or not b.contains(x, y - 1, z):
        return None

    cur_state = snapshot.get_block(x, y, z)
    below_state = snapshot.get_block(x, y - 1, z)
    cur_name, cur_props = parse_block_state(cur_state)

    # Reject standing directly inside a closed iron door cell
    if cur_name == "iron_door" and cur_props.get("open", "false") != "true":
        return None

    # Candidate surface height from block at `(x, y, z)` (carpet, bottom slab, stair, bed, etc.)
    h_surf: float | None = None
    if cur_name.endswith("_carpet") or cur_name == "moss_carpet":
        # Carpet must have solid support beneath it
        if _is_support_block_solid(below_state, schema):
            h_surf = y + 0.0625
    elif cur_name.endswith("_stairs") and cur_props.get("half", "bottom") == "bottom":
        # Bottom stair supports player up to its upper step (`y + 1.0`), approached via `y + 0.5`
        h_surf = y + 1.0
    elif cur_name.endswith("_slab") and cur_props.get("type", "bottom") == "bottom":
        h_surf = y + 0.5
    elif cur_name.endswith("_bed"):
        h_surf = y + 0.5625
    elif cur_name.endswith("_trapdoor") and cur_props.get("open", "false") != "true" and cur_props.get("half", "bottom") == "bottom":
        h_surf = y + 0.1875
    else:
        # Otherwise standing on top of `(x, y - 1, z)` (only if `(x, y - 1, z)` has top surface supporting footprint)
        below_name, below_props = parse_block_state(below_state)
        if below_name.endswith("_fence") or below_name.endswith("_wall"):
            # Fences/walls have 1.5m collision top (y - 1 + 1.5 = y + 0.5) — not normal floor
            return None
        if below_name.endswith("_stairs") and below_props.get("half", "bottom") == "bottom":
            # Bottom stair standing node is already represented at `(x, y - 1, z)` with `h_surf = y`
            return None
        below_boxes = (
            collision_cache.get((x, y - 1, z), ())
            if collision_cache is not None
            else world_collision_boxes_at(snapshot, x, y - 1, z, schema=schema)
        )
        if not below_boxes:
            return None
        # Find highest surface of `(x, y - 1, z)` that supports the player footprint `[x+0.2..x+0.8, z+0.2..z+0.8]`
        px0, px1 = x + 0.5 - PLAYER_HALF_W, x + 0.5 + PLAYER_HALF_W
        pz0, pz1 = z + 0.5 - PLAYER_HALF_W, z + 0.5 + PLAYER_HALF_W
        max_top = -1e9
        for bx0, by0, bz0, bx1, by1, bz1 in below_boxes:
            if bx1 > px0 + EPS and bx0 < px1 - EPS and bz1 > pz0 + EPS and bz0 < pz1 - EPS:
                if by1 > max_top:
                    max_top = by1
        if max_top < y - 0.05:
            # Support is a bottom slab/carpet at y-1 -> that standing node lives at (x, y-1, z), not (x, y, z)
            return None
        h_surf = max_top

    if h_surf is None:
        return None

    # Verify full 0.6 x 1.8 x 0.6 player AABB clearance above `h_surf`
    pbox = player_aabb_at(x + 0.5, h_surf, z + 0.5, PLAYER_HEIGHT)
    if not aabb_is_clear(snapshot, pbox, schema=schema, collision_cache=collision_cache):
        return None

    # For a bottom stair, also verify the lower step (`y + 0.5`) has clearance above its low side
    if cur_name.endswith("_stairs") and cur_props.get("half", "bottom") == "bottom":
        facing = cur_props.get("facing", "north")
        dx, dz = _CARDINAL_DIRS.get(facing, (0, -1))
        # Lower step center is slightly shifted toward `-facing`
        lx = x + 0.5 - 0.25 * dx
        lz = z + 0.5 - 0.25 * dz
        # Check headroom at low step `[y + 0.5, y + 0.5 + 1.8]` ignoring the stair's own upper step
        low_head_box = (x + 0.2, y + 1.0, z + 0.2, x + 0.8, y + 0.5 + PLAYER_HEIGHT, z + 0.8)
        if not aabb_is_clear(snapshot, low_head_box, schema=schema, collision_cache=collision_cache):
            return None
        _ = (lx, lz)

    return round(h_surf, 4)


def _swept_horizontal_clear(
    snapshot: WorldSnapshot,
    x1: int,
    z1: int,
    x2: int,
    z2: int,
    y_foot: float,
    *,
    schema: Mapping[str, dict[str, Any]],
    collision_cache: Mapping[tuple[int, int, int], list[AABB]] | None = None,
) -> bool:
    """Check that the swept AABB moving horizontally from `(x1, z1)` to `(x2, z2)` at `y_foot` is clear."""
    min_x = min(x1, x2) + 0.5 - PLAYER_HALF_W
    max_x = max(x1, x2) + 0.5 + PLAYER_HALF_W
    min_z = min(z1, z2) + 0.5 - PLAYER_HALF_W
    max_z = max(z1, z2) + 0.5 + PLAYER_HALF_W
    swept: AABB = (min_x, y_foot, min_z, max_x, y_foot + PLAYER_HEIGHT, max_z)
    return aabb_is_clear(snapshot, swept, schema=schema, collision_cache=collision_cache)


def can_transition(
    snapshot: WorldSnapshot,
    src: tuple[int, int, int],
    h_src: float,
    dst: tuple[int, int, int],
    h_dst: float,
    *,
    schema: Mapping[str, dict[str, Any]],
    collision_cache: Mapping[tuple[int, int, int], list[AABB]] | None = None,
) -> bool:
    """Check whether a Minecraft player can physically move from `src` to `dst`."""
    sx, sy, sz = src
    tx, ty, tz = dst
    dx, dz = tx - sx, tz - sz
    if abs(dx) > 1 or abs(dz) > 1 or (dx == 0 and dz == 0):
        return False

    dh = round(h_dst - h_src, 4)

    # ── Diagonal transition: must clear BOTH orthogonal intermediate columns (anti-corner-clipping) ──
    if dx != 0 and dz != 0:
        if dh > STEP_HEIGHT or dh < -MAX_SAFE_DROP:
            return False
        y_clear = max(h_src, h_dst)
        # Check both orthogonal intermediate columns across full player height
        inter_a = player_aabb_at(sx + dx + 0.5, y_clear, sz + 0.5, PLAYER_HEIGHT)
        inter_b = player_aabb_at(sx + 0.5, y_clear, sz + dz + 0.5, PLAYER_HEIGHT)
        if not (
            aabb_is_clear(snapshot, inter_a, schema=schema, collision_cache=collision_cache)
            and aabb_is_clear(snapshot, inter_b, schema=schema, collision_cache=collision_cache)
        ):
            return False
        # Also verify swept AABB from src to inter_a/inter_b and into dst
        if not _swept_horizontal_clear(snapshot, sx, sz, sx + dx, sz, y_clear, schema=schema, collision_cache=collision_cache):
            return False
        if not _swept_horizontal_clear(snapshot, sx, sz, sx, sz + dz, y_clear, schema=schema, collision_cache=collision_cache):
            return False
        if not _swept_horizontal_clear(snapshot, sx + dx, sz, tx, tz, y_clear, schema=schema, collision_cache=collision_cache):
            return False
        if not _swept_horizontal_clear(snapshot, sx, sz + dz, tx, tz, y_clear, schema=schema, collision_cache=collision_cache):
            return False
        return True

    # ── Cardinal transition ──
    dst_state = snapshot.get_block(tx, ty, tz)
    dst_name, dst_props = parse_block_state(dst_state)

    if dst_name.endswith("_stairs") and dst_props.get("half", "bottom") == "bottom":
        stair_dir = _CARDINAL_DIRS.get(dst_props.get("facing", "north"), (0, -1))
        low_step_h = ty + 0.5
        if (dx, dz) == stair_dir and -MAX_SAFE_DROP <= (low_step_h - h_src) <= STEP_HEIGHT:
            mid_x = (sx + tx) / 2.0 + 0.5
            mid_z = (sz + tz) / 2.0 + 0.5
            y_step = max(h_src, low_step_h)
            mid_box = player_aabb_at(mid_x, y_step, mid_z, PLAYER_HEIGHT)
            if aabb_is_clear(snapshot, mid_box, schema=schema, collision_cache=collision_cache):
                return True

    src_state = snapshot.get_block(sx, sy, sz)
    src_name, src_props = parse_block_state(src_state)
    if src_name.endswith("_stairs") and src_props.get("half", "bottom") == "bottom":
        stair_dir = _CARDINAL_DIRS.get(src_props.get("facing", "north"), (0, -1))
        if (dx, dz) == (-stair_dir[0], -stair_dir[1]) and -MAX_SAFE_DROP <= dh <= 0.0:
            y_desc = max(h_dst, sy + 0.5)
            mid_x = (sx + tx) / 2.0 + 0.5
            mid_z = (sz + tz) / 2.0 + 0.5
            if aabb_is_clear(snapshot, player_aabb_at(mid_x, y_desc, mid_z, PLAYER_HEIGHT), schema=schema, collision_cache=collision_cache):
                desc_col = player_aabb_at(tx + 0.5, h_dst, tz + 0.5, (y_desc - h_dst) + PLAYER_HEIGHT)
                if aabb_is_clear(snapshot, desc_col, schema=schema, collision_cache=collision_cache):
                    return True

    # Case 1: Flat walk or low step-up (`0 <= Δh <= 0.6`)
    if 0.0 <= dh <= STEP_HEIGHT:
        return _swept_horizontal_clear(snapshot, sx, sz, tx, tz, h_dst, schema=schema, collision_cache=collision_cache)

    # Case 2: Jump step-up (`0.6 < Δh <= 1.25`)
    if STEP_HEIGHT < dh <= MAX_JUMP_HEIGHT:
        jump_col_src = player_aabb_at(sx + 0.5, h_src, sz + 0.5, dh + PLAYER_HEIGHT)
        if not aabb_is_clear(snapshot, jump_col_src, schema=schema, collision_cache=collision_cache):
            return False
        return _swept_horizontal_clear(snapshot, sx, sz, tx, tz, h_dst, schema=schema, collision_cache=collision_cache)

    # Case 3: Safe drop-down (`-3.0 <= Δh < 0`)
    if -MAX_SAFE_DROP <= dh < 0.0:
        if not _swept_horizontal_clear(snapshot, sx, sz, tx, tz, h_src, schema=schema, collision_cache=collision_cache):
            return False
        desc_col = player_aabb_at(tx + 0.5, h_dst, tz + 0.5, (h_src - h_dst) + PLAYER_HEIGHT)
        return aabb_is_clear(snapshot, desc_col, schema=schema, collision_cache=collision_cache)

    return False


def _classify_interior_nodes(
    snapshot: WorldSnapshot,
    standable: Mapping[tuple[int, int, int], float],
    *,
    schema: Mapping[str, dict[str, Any]],
) -> set[tuple[int, int, int]]:
    """Classify which standable nodes belong to the interior (excluding roof & exterior void).

    A standable node `(x, y, z)` is classified as interior iff:
      1. It is the canonical `spawn`, OR
      2. There is a solid block directly above it in column `(x, z)` (`y_above > y`, i.e., under a ceiling/roof), OR
      3. It is horizontally enclosed on at least 3 cardinal directions by constructed solid blocks
         rising above its floor level (handles skylights, roofless interiors, and walled courtyards,
         while excluding exterior ground outside outer walls and top-of-roof surfaces!).
    """
    b = snapshot.bounds

    # Precompute architectural (non-foliage) solid block coordinates for interior classification
    solid_by_col: dict[tuple[int, int], list[int]] = {}
    for (bx, by, bz), st in snapshot.blocks.items():
        bname, _ = parse_block_state(st)
        if bname.endswith("_leaves"):
            continue
        if block_collision_boxes(st, schema=schema, allow_operable_doors=False):
            solid_by_col.setdefault((bx, bz), []).append(by)
    max_y_by_col: dict[tuple[int, int], int] = {
        col: max(ys) for col, ys in solid_by_col.items()
    }

    interior: set[tuple[int, int, int]] = set()
    for node, h_surf in standable.items():
        x, y, z = node
        if node == snapshot.spawn:
            interior.add(node)
            continue

        # Criterion 1: Covered by a ceiling/roof block directly above
        col_ys = solid_by_col.get((x, z), ())
        if any(cy > y + 1 for cy in col_ys):
            interior.add(node)
            continue

        # Criterion 2: Horizontally enclosed on >=3 cardinal sides by walls taller than `h_surf`
        enclosed_sides = 0
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cx, cz = x + dx, z + dz
            hit = False
            while b.min_x <= cx <= b.max_x and b.min_z <= cz <= b.max_z:
                top_y = max_y_by_col.get((cx, cz))
                if top_y is not None and top_y >= int(h_surf):
                    hit = True
                    break
                cx += dx
                cz += dz
            if hit:
                enclosed_sides += 1

        if enclosed_sides >= 3:
            interior.add(node)

    return interior


@dataclass(frozen=True)
class NavigabilityResult:
    """Minecraft-accurate BFS navigability verification metrics."""

    spawn: tuple[int, int, int]
    spawn_valid: bool
    spawn_surface_y: float | None
    total_standable_cells: int
    total_interior_cells: int
    reachable_cells: int
    unreachable_cells: int
    reachable_coverage_ratio: float
    inaccessible_component_count: int
    largest_inaccessible_component_cells: int
    inaccessible_bboxes: list[dict[str, Any]]
    reachable_nodes: dict[tuple[int, int, int], float] = field(repr=False)
    interior_nodes: dict[tuple[int, int, int], float] = field(repr=False)
    compute_ms: float = 0.0

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "spawn": list(self.spawn),
            "spawn_valid": self.spawn_valid,
            "spawn_surface_y": self.spawn_surface_y,
            "total_standable_cells": self.total_standable_cells,
            "total_interior_cells": self.total_interior_cells,
            "reachable_cells": self.reachable_cells,
            "unreachable_cells": self.unreachable_cells,
            "reachable_coverage_ratio": self.reachable_coverage_ratio,
            "inaccessible_component_count": self.inaccessible_component_count,
            "largest_inaccessible_component_cells": self.largest_inaccessible_component_cells,
            "inaccessible_bboxes": self.inaccessible_bboxes,
            "compute_ms": self.compute_ms,
        }


def compute_navigability_bfs(
    snapshot: WorldSnapshot,
    *,
    spawn_override: tuple[int, int, int] | None = None,
    schema: Mapping[str, dict[str, Any]] | None = None,
) -> NavigabilityResult:
    """Extract the Minecraft-accurate player movement graph and run BFS from canonical spawn."""
    t0 = time.perf_counter()
    blk_schema = schema if schema is not None else load_mc_1_20_4_schema()
    b = snapshot.bounds
    spawn = spawn_override or snapshot.spawn

    # Precompute collision AABBs once (O(|blocks|)) for fast BFS
    collision_cache = _build_collision_cache(snapshot, schema=blk_schema, allow_operable_doors=True)

    # 1. Extract all valid standable nodes `(x, y, z) -> h_surf` by scanning only candidates near placed blocks
    candidates: set[tuple[int, int, int]] = set()
    for bx, by, bz in snapshot.blocks.keys():
        if b.contains(bx, by, bz) and by >= b.min_y + 1:
            candidates.add((bx, by, bz))
        if b.contains(bx, by + 1, bz):
            candidates.add((bx, by + 1, bz))

    standable: dict[tuple[int, int, int], float] = {}
    for x, y, z in candidates:
        h_surf = standing_surface_height(
            snapshot, x, y, z, schema=blk_schema, collision_cache=collision_cache
        )
        if h_surf is not None:
            standable[(x, y, z)] = h_surf

    # 2. Classify interior standable nodes (excluding roofs and exterior outside-the-walls ground)
    interior_set = _classify_interior_nodes(snapshot, standable, schema=blk_schema)
    interior_nodes = {k: standable[k] for k in interior_set}

    # Index standable nodes by (x, z) column for O(1) neighbor lookup across height deltas
    by_col: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for node in standable:
        by_col.setdefault((node[0], node[2]), []).append(node)

    def valid_neighbors(node: tuple[int, int, int]) -> list[tuple[int, int, int]]:
        x, y, z = node
        h_src = standable[node]
        out: list[tuple[int, int, int]] = []
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dz == 0:
                    continue
                for cand in by_col.get((x + dx, z + dz), ()):
                    h_dst = standable[cand]
                    dh = h_dst - h_src
                    if dh > MAX_JUMP_HEIGHT + EPS or dh < -MAX_SAFE_DROP - EPS:
                        continue
                    if can_transition(
                        snapshot,
                        node,
                        h_src,
                        cand,
                        h_dst,
                        schema=blk_schema,
                        collision_cache=collision_cache,
                    ):
                        out.append(cand)
        return out

    # 3. Run BFS from canonical spawn
    spawn_valid = spawn in standable
    spawn_surface_y = standable.get(spawn)
    reachable_all: set[tuple[int, int, int]] = set()
    if spawn_valid:
        q = deque([spawn])
        reachable_all.add(spawn)
        while q:
            cur = q.popleft()
            for nxt in valid_neighbors(cur):
                if nxt not in reachable_all:
                    reachable_all.add(nxt)
                    q.append(nxt)

    reachable_interior = {n: standable[n] for n in interior_set if n in reachable_all}

    # 4. Connected components of unreachable interior cells
    unreachable_set = interior_set - set(reachable_interior.keys())
    visited: set[tuple[int, int, int]] = set()
    components: list[dict[str, Any]] = []

    for cell in sorted(unreachable_set):
        if cell in visited:
            continue
        comp: list[tuple[int, int, int]] = []
        q = deque([cell])
        visited.add(cell)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in valid_neighbors(cur):
                if nxt in unreachable_set and nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        components.append(
            {
                "cell_count": len(comp),
                "bbox": {
                    "min": [
                        min(c[0] for c in comp),
                        min(c[1] for c in comp),
                        min(c[2] for c in comp),
                    ],
                    "max": [
                        max(c[0] for c in comp),
                        max(c[1] for c in comp),
                        max(c[2] for c in comp),
                    ],
                },
            }
        )

    components.sort(key=lambda c: -c["cell_count"])
    total_interior = len(interior_set)
    reachable_count = len(reachable_interior)
    unreachable_count = len(unreachable_set)
    coverage = round(reachable_count / total_interior, 4) if total_interior > 0 else 0.0
    largest_comp = components[0]["cell_count"] if components else 0

    return NavigabilityResult(
        spawn=spawn,
        spawn_valid=spawn_valid,
        spawn_surface_y=spawn_surface_y,
        total_standable_cells=len(standable),
        total_interior_cells=total_interior,
        reachable_cells=reachable_count,
        unreachable_cells=unreachable_count,
        reachable_coverage_ratio=coverage,
        inaccessible_component_count=len(components),
        largest_inaccessible_component_cells=largest_comp,
        inaccessible_bboxes=components,
        reachable_nodes=reachable_interior,
        interior_nodes=interior_nodes,
        compute_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


@dataclass(frozen=True)
class DeterministicVerificationResult:
    """All individual deterministic structural + navigability metrics (no reward weights)."""

    bounds_compliant: bool
    out_of_bounds_count: int
    budget_compliant: bool
    block_count: int
    max_blocks: int
    schema_valid: bool
    invalid_block_states: list[dict[str, Any]]
    multiblock_integrity_ok: bool
    multiblock_issues: list[str]
    support_integrity_ok: bool
    support_issues: list[str]
    rollout_violations: dict[str, int]
    navigability: NavigabilityResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds_compliant": self.bounds_compliant,
            "out_of_bounds_count": self.out_of_bounds_count,
            "budget_compliant": self.budget_compliant,
            "block_count": self.block_count,
            "max_blocks": self.max_blocks,
            "schema_valid": self.schema_valid,
            "invalid_block_state_count": len(self.invalid_block_states),
            "invalid_block_states": self.invalid_block_states[:20],
            "multiblock_integrity_ok": self.multiblock_integrity_ok,
            "multiblock_issues": self.multiblock_issues[:20],
            "support_integrity_ok": self.support_integrity_ok,
            "support_issues": self.support_issues[:20],
            "rollout_violations": dict(self.rollout_violations),
            "navigability": self.navigability.to_metrics_dict(),
        }


def verify_deterministic(
    snapshot: WorldSnapshot,
    *,
    schema: Mapping[str, dict[str, Any]] | None = None,
) -> DeterministicVerificationResult:
    """Run all deterministic structural, schema, integrity, and BFS navigability checks."""
    blk_schema = schema if schema is not None else load_mc_1_20_4_schema()
    allowed_set = set(snapshot.allowed_materials) if snapshot.allowed_materials is not None else None

    out_of_bounds = 0
    invalid_states: list[dict[str, Any]] = []
    multiblock_issues: list[str] = []
    support_issues: list[str] = []

    for (x, y, z), st in snapshot.blocks.items():
        if not snapshot.bounds.contains(x, y, z):
            out_of_bounds += 1
        try:
            validate_block_state(st, schema=blk_schema, allowed_materials=allowed_set)
        except WorldConstraintError as exc:
            invalid_states.append({"pos": [x, y, z], "state": st, "error": str(exc)})
            continue

        name, props = parse_block_state(st)

        # Multi-block integrity: doors (`half=lower` <-> `half=upper`)
        if name.endswith("_door"):
            half = props.get("half", "lower")
            partner_y = y + 1 if half == "lower" else y - 1
            partner_half = "upper" if half == "lower" else "lower"
            p_st = snapshot.get_block(x, partner_y, z)
            p_name, p_props = parse_block_state(p_st)
            if p_name != name or p_props.get("half", "lower") != partner_half:
                multiblock_issues.append(
                    f"Incomplete door at ({x},{y},{z}) ({name}[half={half}]): missing {partner_half} at y={partner_y}"
                )

        # Multi-block integrity: beds (`part=foot` <-> `part=head`)
        if name.endswith("_bed"):
            part = props.get("part", "foot")
            facing = props.get("facing", "north")
            dx, dz = _CARDINAL_DIRS.get(facing, (0, -1))
            if part == "head":
                dx, dz = -dx, -dz
            px, pz = x + dx, z + dz
            p_st = snapshot.get_block(px, y, pz)
            p_name, p_props = parse_block_state(p_st)
            expected_part = "head" if part == "foot" else "foot"
            if p_name != name or p_props.get("part", "foot") != expected_part:
                multiblock_issues.append(
                    f"Incomplete bed at ({x},{y},{z}) ({name}[part={part}]): missing {expected_part} at ({px},{y},{pz})"
                )

        # Support/attachment integrity checks
        if name.endswith("_carpet") or name == "moss_carpet":
            if snapshot.get_block(x, y - 1, z) == "minecraft:air":
                support_issues.append(f"Floating carpet at ({x},{y},{z}) with air below")
        elif name in ("torch", "soul_torch", "redstone_torch"):
            if not _is_support_block_solid(snapshot.get_block(x, y - 1, z), blk_schema):
                support_issues.append(f"Floating standing torch at ({x},{y},{z})")
        elif name in ("wall_torch", "soul_wall_torch", "redstone_wall_torch"):
            facing = props.get("facing", "north")
            opp = _OPPOSITE_DIR.get(facing, "south")
            dx, dz = _CARDINAL_DIRS[opp]
            if not _is_support_block_solid(snapshot.get_block(x + dx, y, z + dz), blk_schema):
                support_issues.append(f"Unattached wall torch at ({x},{y},{z}) (facing={facing})")
        elif name in ("lantern", "soul_lantern"):
            if props.get("hanging", "false") == "true":
                if snapshot.get_block(x, y + 1, z) == "minecraft:air":
                    support_issues.append(f"Floating hanging lantern at ({x},{y},{z}) with air above")
            else:
                if snapshot.get_block(x, y - 1, z) == "minecraft:air":
                    support_issues.append(f"Floating standing lantern at ({x},{y},{z}) with air below")

    nav = compute_navigability_bfs(snapshot, schema=blk_schema)

    return DeterministicVerificationResult(
        bounds_compliant=(out_of_bounds == 0),
        out_of_bounds_count=out_of_bounds,
        budget_compliant=(snapshot.block_count <= snapshot.max_blocks),
        block_count=snapshot.block_count,
        max_blocks=snapshot.max_blocks,
        schema_valid=(len(invalid_states) == 0),
        invalid_block_states=invalid_states,
        multiblock_integrity_ok=(len(multiblock_issues) == 0),
        multiblock_issues=multiblock_issues,
        support_integrity_ok=(len(support_issues) == 0),
        support_issues=support_issues,
        rollout_violations=dict(snapshot.violations),
        navigability=nav,
    )


def verify_and_render_artifacts(
    snapshot: WorldSnapshot,
    out_dir: Any,
    *,
    reference_image: Any = None,
    additional_perspectives: Any = None,
    comparison_views: list[Any] | None = None,
    num_interior_views: int = 3,
    enable_showcase_comparison: bool = True,
    showcase_time_of_day: int = 2400,
    eval_renders_subdir: str = "eval_renders",
) -> dict[str, Any]:
    """Run deterministic + BFS verification, trusted camera planning, Evaluation renders,
    AND always generate `comparison_eval_vs_showcase.png` inside `out_dir`.

    Exposes all individual verification/render outputs directly without committing
    production RL reward weights (Principle 5: Deferred Shared Pipeline).
    """
    from pathlib import Path

    from .camera_planner import plan_evaluation_cameras
    from .renderer import EvaluationSceneRenderer, render_comparison_eval_vs_showcase

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ref_path = Path(reference_image) if reference_image is not None else None
    extra_paths = [Path(p) for p in (additional_perspectives or [])]

    det = verify_deterministic(snapshot)
    portfolio = plan_evaluation_cameras(
        snapshot,
        nav=det.navigability,
        num_interior_views=num_interior_views,
    )

    eval_renderer = EvaluationSceneRenderer()
    eval_render_res = eval_renderer.render_portfolio(
        snapshot,
        portfolio,
        out_dir=out_path / eval_renders_subdir,
    )

    comparison_res = render_comparison_eval_vs_showcase(
        snapshot,
        out_dir=out_path,
        views=comparison_views,
        portfolio=portfolio,
        reference_image=ref_path,
        additional_perspectives=extra_paths,
        time_of_day=showcase_time_of_day,
        enable_showcase=enable_showcase_comparison,
    )

    return {
        "deterministic": det,
        "camera_portfolio": portfolio,
        "eval_render": eval_render_res,
        "comparison_eval_vs_showcase": comparison_res,
    }
