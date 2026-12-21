"""Trusted environment-controlled evaluation camera planner.

Operates strictly post-freeze over an immutable `WorldSnapshot` and `NavigabilityResult`
(never controlled by the agent):
1. Reference-aligned perspective using the exact environment-owned canonical reference pose.
2. Coverage-driven interior perspectives selected from reachable interior standing cells
   at player eye height (+1.62), filtered by:
   - Anti-clipping clearance radius (`>= 0.35` blocks from all solid collision AABBs)
   - Coarse frustum raycast occlusion (`< 1.2` block wall/pillar stare rejection)
   - Void-escape rejection (staring out into empty void)
   - Greedy maximum novel interior voxel surface coverage
3. Deterministic ceiling-cutaway overviews (`top_down_cutaway`, `isometric_cutaway`)
   using non-destructive `max_y_clip` computed from frozen geometry.
4. Graceful fallback when `valid_interior_cameras == 0` (e.g., solid cube or empty void).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

from .verifier import (
    AABB,
    NavigabilityResult,
    block_collision_boxes,
    compute_navigability_bfs,
    world_collision_boxes_at,
)
from .world import WorldSnapshot, load_mc_1_20_4_schema

PLAYER_EYE_HEIGHT = 1.62
DEFAULT_MIN_CLEARANCE = 0.35
NEAR_OCCLUSION_DIST = 1.2


@dataclass(frozen=True)
class PlannedCamera:
    """Single environment-planned evaluation camera view."""

    name: str
    role: Literal[
        "reference_aligned",
        "interior_coverage",
        "top_down_cutaway",
        "isometric_cutaway",
    ]
    pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov: float = 74.0
    preset: Literal["perspective", "isometric"] = "perspective"
    cutaway: bool = False
    iso_pitch: float = 36.0
    iso_yaw: float = 45.0
    clearance_ok: bool = True
    near_occlusion_ratio: float = 0.0
    void_escape_ratio: float = 0.0
    novel_voxels_covered: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "pos": list(self.pos),
            "look_at": list(self.look_at),
            "fov": self.fov,
            "preset": self.preset,
            "cutaway": self.cutaway,
            "iso_pitch": self.iso_pitch,
            "iso_yaw": self.iso_yaw,
            "clearance_ok": self.clearance_ok,
            "near_occlusion_ratio": self.near_occlusion_ratio,
            "void_escape_ratio": self.void_escape_ratio,
            "novel_voxels_covered": self.novel_voxels_covered,
        }


@dataclass(frozen=True)
class PlannedCameraPortfolio:
    """Complete trusted evaluation camera portfolio and geometric diagnostics."""

    cameras: tuple[PlannedCamera, ...]
    cutaway_y: int
    valid_interior_cameras: int
    candidates_evaluated: int
    candidates_rejected_clipping: int
    candidates_rejected_occlusion: int
    candidates_rejected_void: int
    total_unique_voxels_covered: int
    reference_camera_clear: bool
    fallback_triggered: bool

    def to_diagnostics_dict(self) -> dict[str, Any]:
        return {
            "cutaway_y": self.cutaway_y,
            "valid_interior_cameras": self.valid_interior_cameras,
            "candidates_evaluated": self.candidates_evaluated,
            "candidates_rejected_clipping": self.candidates_rejected_clipping,
            "candidates_rejected_occlusion": self.candidates_rejected_occlusion,
            "candidates_rejected_void": self.candidates_rejected_void,
            "total_unique_voxels_covered": self.total_unique_voxels_covered,
            "reference_camera_clear": self.reference_camera_clear,
            "fallback_triggered": self.fallback_triggered,
            "cameras": [c.to_dict() for c in self.cameras],
        }


def _point_to_aabb_distance(p: tuple[float, float, float], box: AABB) -> float:
    dx = max(box[0] - p[0], 0.0, p[0] - box[3])
    dy = max(box[1] - p[1], 0.0, p[1] - box[4])
    dz = max(box[2] - p[2], 0.0, p[2] - box[5])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def has_camera_clearance(
    snapshot: WorldSnapshot,
    pos: tuple[float, float, float],
    *,
    min_clearance: float = DEFAULT_MIN_CLEARANCE,
) -> bool:
    """Return True iff `pos` is at least `min_clearance` blocks away from every solid AABB."""
    schema = load_mc_1_20_4_schema()
    px, py, pz = pos
    cx, cy, cz = math.floor(px), math.floor(py), math.floor(pz)

    for bx in range(cx - 1, cx + 2):
        for by in range(cy - 1, cy + 2):
            for bz in range(cz - 1, cz + 2):
                boxes = world_collision_boxes_at(
                    snapshot, bx, by, bz, schema=schema, allow_operable_doors=False
                )
                for box in boxes:
                    if _point_to_aabb_distance(pos, box) < min_clearance:
                        return False
    return True


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-9:
        return (0.0, 0.0, -1.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _build_opaque_set(snapshot: WorldSnapshot) -> set[tuple[int, int, int]]:
    """Build set of solid/visually-occluding voxel coordinates for fast raycasting."""
    schema = load_mc_1_20_4_schema()
    solid: set[tuple[int, int, int]] = set()
    for pos, st in snapshot.blocks.items():
        if block_collision_boxes(st, schema=schema, allow_operable_doors=False):
            solid.add(pos)
    return solid


def _cast_ray_voxel(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    solid_voxels: set[tuple[int, int, int]],
    bounds_tuple: tuple[int, int, int, int, int, int],
    *,
    max_dist: float = 36.0,
    step: float = 0.25,
) -> tuple[float | None, tuple[int, int, int] | None]:
    """March a ray through the voxel grid; return `(hit_dist, hit_voxel)` or `(None, None)` if void."""
    min_x, max_x, min_y, max_y, min_z, max_z = bounds_tuple
    ox, oy, oz = origin
    dx, dy, dz = direction

    t = 0.20
    while t <= max_dist:
        px = ox + dx * t
        py = oy + dy * t
        pz = oz + dz * t
        ix, iy, iz = math.floor(px), math.floor(py), math.floor(pz)
        if ix < min_x or ix > max_x or iy < min_y or iy > max_y or iz < min_z or iz > max_z:
            return None, None
        if (ix, iy, iz) in solid_voxels:
            return t, (ix, iy, iz)
        t += step
    return None, None


@dataclass(frozen=True)
class FrustumAnalysis:
    near_occlusion_ratio: float
    void_escape_ratio: float
    visible_voxels: frozenset[tuple[int, int, int]]


def evaluate_camera_frustum(
    snapshot: WorldSnapshot,
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    fov_deg: float = 74.0,
    *,
    solid_voxels: set[tuple[int, int, int]] | None = None,
    grid_w: int = 7,
    grid_h: int = 5,
    aspect: float = 4.0 / 3.0,
) -> FrustumAnalysis:
    """Cast a coarse frustum ray grid to detect immediate occlusion, void escape, and visible surfaces."""
    solids = solid_voxels if solid_voxels is not None else _build_opaque_set(snapshot)
    b = snapshot.bounds
    bt = (b.min_x, b.max_x, b.min_y, b.max_y, b.min_z, b.max_z)

    fwd = _normalize((look_at[0] - pos[0], look_at[1] - pos[1], look_at[2] - pos[2]))
    world_up = (0.0, 1.0, 0.0)
    if abs(fwd[1]) > 0.98:
        world_up = (0.0, 0.0, 1.0)
    right = _normalize(_cross(fwd, world_up))
    up = _normalize(_cross(right, fwd))

    half_h = math.tan(math.radians(fov_deg) / 2.0)
    half_w = half_h * aspect

    total_rays = grid_w * grid_h
    near_hits = 0
    void_hits = 0
    visible: set[tuple[int, int, int]] = set()

    for iy in range(grid_h):
        ny = ((iy + 0.5) / grid_h) * 2.0 - 1.0
        for ix in range(grid_w):
            nx = ((ix + 0.5) / grid_w) * 2.0 - 1.0
            rx = fwd[0] + right[0] * (nx * half_w) + up[0] * (ny * half_h)
            ry = fwd[1] + right[1] * (nx * half_w) + up[1] * (ny * half_h)
            rz = fwd[2] + right[2] * (nx * half_w) + up[2] * (ny * half_h)
            ray_dir = _normalize((rx, ry, rz))

            hit_t, hit_vox = _cast_ray_voxel(pos, ray_dir, solids, bt)
            if hit_vox is None or hit_t is None:
                void_hits += 1
            elif hit_t < NEAR_OCCLUSION_DIST:
                near_hits += 1
            else:
                visible.add(hit_vox)

    return FrustumAnalysis(
        near_occlusion_ratio=round(near_hits / total_rays, 4),
        void_escape_ratio=round(void_hits / total_rays, 4),
        visible_voxels=frozenset(visible),
    )


def _infer_cutaway_y(
    snapshot: WorldSnapshot,
    nav: NavigabilityResult,
) -> int:
    """Deterministically infer interior ceiling cutaway height from frozen geometry."""
    b = snapshot.bounds
    if not snapshot.blocks:
        return max(b.min_y + 1, b.max_y - 1)

    # Identify highest floor elevation among interior standable cells
    if nav.interior_nodes:
        floor_ys = [int(math.floor(h)) for h in nav.interior_nodes.values()]
        base_floor = min(floor_ys)
    else:
        base_floor = b.min_y + 1

    # Count horizontal block density per Y slice above floor to locate ceiling slab
    counts_by_y: dict[int, int] = {}
    for (_, y, _) in snapshot.blocks.keys():
        counts_by_y[y] = counts_by_y.get(y, 0) + 1

    max_occ_y = max(counts_by_y.keys())
    # Look for the LOWEST dense horizontal ceiling layer above `base_floor + 3`
    # so multi-layer ceilings/roofs (e.g., interior slats at y=6 + roof deck at y=7)
    # are ALL cleanly removed from top-down and isometric cutaways!
    candidate_ys = [y for y in sorted(counts_by_y.keys()) if y >= base_floor + 3]
    if candidate_ys:
        max_density = max(counts_by_y[y] for y in candidate_ys)
        if max_density < 8:
            # No layer qualifies as a ceiling. Keep even a lone floating block visible.
            return max_occ_y
        ceiling_y = min(
            y for y in candidate_ys if counts_by_y[y] >= max(8, int(0.6 * max_density))
        )
        return max(base_floor + 2, min(max_occ_y, ceiling_y - 1))

    return max(b.min_y + 1, min(b.max_y - 1, max_occ_y - 1))


def _farthest_point_sample(
    nodes: list[tuple[int, int, int]],
    anchor: tuple[float, float, float],
    max_points: int,
) -> list[tuple[int, int, int]]:
    """Deterministically sample spatially dispersed reachable cells via farthest-point sampling."""
    if len(nodes) <= max_points:
        return sorted(nodes)

    ordered = sorted(nodes)
    # Seed with cell farthest from canonical reference camera
    selected: list[tuple[int, int, int]] = []
    first = max(
        ordered,
        key=lambda n: (
            (n[0] + 0.5 - anchor[0]) ** 2
            + (n[1] + 0.5 - anchor[1]) ** 2
            + (n[2] + 0.5 - anchor[2]) ** 2,
            n,
        ),
    )
    selected.append(first)
    remaining = [n for n in ordered if n != first]

    while len(selected) < max_points and remaining:
        nxt = max(
            remaining,
            key=lambda n: (
                min(
                    (n[0] - s[0]) ** 2 + (n[1] - s[1]) ** 2 + (n[2] - s[2]) ** 2
                    for s in selected
                ),
                n,
            ),
        )
        selected.append(nxt)
        remaining.remove(nxt)
    return selected


def plan_evaluation_cameras(
    snapshot: WorldSnapshot,
    nav: NavigabilityResult | None = None,
    *,
    num_interior_views: int = 3,
    min_clearance: float = DEFAULT_MIN_CLEARANCE,
    max_near_occlusion: float = 0.30,
    max_void_escape: float = 0.65,
    min_visible_voxels: int = 4,
    min_camera_separation: float = 2.0,
) -> PlannedCameraPortfolio:
    """Plan the complete trusted evaluation camera portfolio strictly from frozen state."""
    nav_res = nav if nav is not None else compute_navigability_bfs(snapshot)
    solids = _build_opaque_set(snapshot)
    ref_cam = snapshot.canonical_reference_camera

    # 1. Reference-aligned perspective (always environment-owned canonical anchor)
    ref_clear = has_camera_clearance(snapshot, ref_cam.pos, min_clearance=min_clearance)
    ref_frustum = evaluate_camera_frustum(
        snapshot, ref_cam.pos, ref_cam.look_at, ref_cam.fov, solid_voxels=solids
    )
    planned: list[PlannedCamera] = [
        PlannedCamera(
            name="01_reference_aligned",
            role="reference_aligned",
            pos=ref_cam.pos,
            look_at=ref_cam.look_at,
            fov=ref_cam.fov,
            preset="perspective",
            cutaway=False,
            clearance_ok=ref_clear,
            near_occlusion_ratio=ref_frustum.near_occlusion_ratio,
            void_escape_ratio=ref_frustum.void_escape_ratio,
            novel_voxels_covered=len(ref_frustum.visible_voxels),
        )
    ]

    covered_voxels: set[tuple[int, int, int]] = set(ref_frustum.visible_voxels)

    # 2. Coverage-driven interior perspectives from reachable standing cells
    candidates_evaluated = 0
    rejected_clipping = 0
    rejected_occlusion = 0
    rejected_void = 0

    valid_candidates: list[tuple[tuple[float, float, float], tuple[float, float, float], FrustumAnalysis]] = []

    reachable_list = list(nav_res.reachable_nodes.keys())
    # Prefer walkable floor-level cells (within 0.6 blocks of a primary floor elevation that has
    # broad walkable footprint) over perched-on-furniture 1-block tops when floor cells exist.
    if reachable_list:
        by_floor_bucket: dict[int, list[tuple[int, int, int]]] = {}
        for cell in reachable_list:
            bucket = int(math.floor(nav_res.reachable_nodes[cell]))
            by_floor_bucket.setdefault(bucket, []).append(cell)
        # Keep any floor level with >= 12 reachable cells (covers multi-story landings while
        # filtering out tiny isolated furniture tops like 2-block sideboards or tables!)
        primary_floor_cells = [
            c for cells in by_floor_bucket.values() if len(cells) >= 12 for c in cells
        ]
        if len(primary_floor_cells) >= 6:
            reachable_list = primary_floor_cells
    sampled_cells = _farthest_point_sample(reachable_list, ref_cam.pos, max_points=24)

    # 8 horizontal yaw angles around compass with gentle architectural pitch (-4 deg)
    yaw_angles_deg = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    pitch_rad = math.radians(-4.0)

    for cell in sampled_cells:
        h_surf = nav_res.reachable_nodes[cell]
        cx, cz = cell[0] + 0.5, cell[2] + 0.5
        # Try player eye height (+1.62), with slight crouch fallback (+1.35) only if ceiling beam clips at +1.62
        eye_pos = (round(cx, 3), round(h_surf + PLAYER_EYE_HEIGHT, 3), round(cz, 3))
        if not has_camera_clearance(snapshot, eye_pos, min_clearance=min_clearance):
            alt_pos = (round(cx, 3), round(h_surf + 1.35, 3), round(cz, 3))
            if has_camera_clearance(snapshot, alt_pos, min_clearance=min_clearance):
                eye_pos = alt_pos
            else:
                candidates_evaluated += len(yaw_angles_deg)
                rejected_clipping += len(yaw_angles_deg)
                continue

        for yaw_deg in yaw_angles_deg:
            candidates_evaluated += 1
            yaw_rad = math.radians(yaw_deg)
            dx = math.sin(yaw_rad) * math.cos(pitch_rad)
            dy = math.sin(pitch_rad)
            dz = -math.cos(yaw_rad) * math.cos(pitch_rad)
            target = (
                round(eye_pos[0] + dx * 6.0, 3),
                round(eye_pos[1] + dy * 6.0, 3),
                round(eye_pos[2] + dz * 6.0, 3),
            )
            analysis = evaluate_camera_frustum(
                snapshot, eye_pos, target, 76.0, solid_voxels=solids
            )
            if analysis.near_occlusion_ratio > max_near_occlusion:
                rejected_occlusion += 1
                continue
            if analysis.void_escape_ratio > max_void_escape:
                rejected_void += 1
                continue
            if len(analysis.visible_voxels) < min_visible_voxels:
                rejected_void += 1
                continue
            valid_candidates.append((eye_pos, target, analysis))

    # Greedy maximum novel surface coverage with spatial dispersion
    selected_positions: list[tuple[float, float, float]] = [ref_cam.pos]
    selected_interior = 0
    remaining_cands = list(valid_candidates)

    for idx in range(1, num_interior_views + 1):
        if not remaining_cands:
            break

        def _score_cand(
            item: tuple[tuple[float, float, float], tuple[float, float, float], FrustumAnalysis],
        ) -> tuple[int, float, int]:
            pos, _tgt, ana = item
            novel = len(ana.visible_voxels - covered_voxels)
            min_dist = min(
                math.dist(pos, sp) for sp in selected_positions
            )
            separated = 1 if min_dist >= min_camera_separation else 0
            # Prioritize separated poses with highest novel interior voxel coverage & low occlusion
            return (
                separated,
                novel - 5.0 * ana.near_occlusion_ratio - 3.0 * ana.void_escape_ratio,
                len(ana.visible_voxels),
            )

        best = max(remaining_cands, key=_score_cand)
        pos, target, ana = best
        novel_cnt = len(ana.visible_voxels - covered_voxels)
        covered_voxels.update(ana.visible_voxels)
        selected_positions.append(pos)
        selected_interior += 1
        planned.append(
            PlannedCamera(
                name=f"{idx + 1:02d}_interior_coverage_{idx}",
                role="interior_coverage",
                pos=pos,
                look_at=target,
                fov=76.0,
                preset="perspective",
                cutaway=False,
                clearance_ok=True,
                near_occlusion_ratio=ana.near_occlusion_ratio,
                void_escape_ratio=ana.void_escape_ratio,
                novel_voxels_covered=novel_cnt,
            )
        )
        # Drop candidates at the exact same camera position so views come from distinct vantage points
        remaining_cands = [c for c in remaining_cands if math.dist(c[0], pos) >= 1.25]

    # 3. Deterministic structural cutaway overviews (always emitted, including fallback case!)
    cutaway_y = _infer_cutaway_y(snapshot, nav_res)
    b = snapshot.bounds
    cx_mid = round((b.min_x + b.max_x + 1) / 2.0, 3)
    cz_mid = round((b.min_z + b.max_z + 1) / 2.0, 3)
    span = max(b.width, b.length)
    top_y = round(float(b.max_y) + max(8.0, span * 0.9), 3)

    next_idx = len(planned) + 1
    planned.append(
        PlannedCamera(
            name=f"{next_idx:02d}_top_down_cutaway",
            role="top_down_cutaway",
            pos=(cx_mid, top_y, round(cz_mid + 0.5, 3)),
            look_at=(cx_mid, float(b.min_y + 1), cz_mid),
            fov=54.0,
            preset="perspective",
            cutaway=True,
            clearance_ok=True,
        )
    )
    planned.append(
        PlannedCamera(
            name=f"{next_idx + 1:02d}_isometric_cutaway",
            role="isometric_cutaway",
            pos=(float(b.max_x + span), float(b.max_y + span), float(b.max_z + span)),
            look_at=(cx_mid, float(b.min_y + 2), cz_mid),
            fov=54.0,
            preset="isometric",
            cutaway=True,
            iso_pitch=36.0,
            iso_yaw=45.0,
            clearance_ok=True,
        )
    )

    return PlannedCameraPortfolio(
        cameras=tuple(planned),
        cutaway_y=cutaway_y,
        valid_interior_cameras=selected_interior,
        candidates_evaluated=candidates_evaluated,
        candidates_rejected_clipping=rejected_clipping,
        candidates_rejected_occlusion=rejected_occlusion,
        candidates_rejected_void=rejected_void,
        total_unique_voxels_covered=len(covered_voxels),
        reference_camera_clear=ref_clear,
        fallback_triggered=(selected_interior == 0),
    )
