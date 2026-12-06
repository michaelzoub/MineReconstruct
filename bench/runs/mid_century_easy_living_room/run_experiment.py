#!/usr/bin/env python3
"""End-to-end validation experiment on `mid_century_easy_living_room`.

Strictly exercises all six MineReconstruct core principles using the validated
modules in `env/mine_reconstruct/`:
1. Minimal, Primitive Agent Interface — procedural Python `def build(world):`
   executed via `run_program_atomic` (AST-allowlisted, killable worker, atomic
   rollback) using ONLY `world.set_block`, `world.fill`, `world.get_block`.
2. Trusted Environment Control — environment-owned canonical spawn & reference
   camera anchor, irreversible `world.freeze() -> WorldSnapshot`, post-freeze
   mutation guard, and coverage-driven anti-clipped `plan_evaluation_cameras`.
3. Holistic Multi-View Multimodal Evaluation — `HolisticMultimodalJudge` across
   all 5 axes (`compositional_fidelity`, `spatial_interpretation`,
   `visual_architectural_similarity`, `completeness`, `multi_view_coherence`)
   with `per_view_observations` emitted before scores and `VerifierPrivateContext`
   (additional perspectives + private criteria) strictly on the trusted side.
4. Minecraft-Accurate Deterministic Verification — `verify_deterministic` with
   0.6x1.8x0.6 player hitbox, collision geometry, headroom, BFS coverage,
   inaccessible components, and MC 1.20.4 schema/multiblock/support checks.
5. Deferred Shared Pipeline — calls each component individually and reports all
   individual metrics cleanly without committing production RL reward weights.
6. Simplicity & Isolation — lightweight isolated `VoxelWorld` + decoupled rendering.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
ENV_DIR = REPO_ROOT / "env"
if str(ENV_DIR) not in sys.path:
    sys.path.insert(0, str(ENV_DIR))

from mine_reconstruct import (  # noqa: E402
    BuildBounds,
    CameraPose,
    ComparisonViewSpec,
    EvaluationSceneRenderer,
    HolisticMultimodalJudge,
    RenderShotSpec,
    VoxelWorld,
    WorldFrozenError,
    format_candidate_view_labels,
    load_eval_dataset,
    plan_evaluation_cameras,
    run_program_atomic,
    verify_and_render_artifacts,
    verify_deterministic,
)

# ── Environment-owned task bounds, canonical spawn, and reference camera anchor ──
BOUNDS = BuildBounds(min_x=0, max_x=15, min_y=0, max_y=8, min_z=0, max_z=15)
MAX_BLOCKS = 4096
CANONICAL_SPAWN = (5, 1, 13)
CANONICAL_REF_CAMERA = CameraPose(
    pos=(4.4, 2.62, 13.4),
    look_at=(9.2, 2.55, 2.2),
    fov=72.0,
)

# ── Agent-authored procedural builder (STRICTLY primitives: set_block / fill / get_block) ──
AGENT_BUILDER_PROGRAM = '''
def build_slatted_ceiling(world, x1, x2, z1, z2, y_ceil):
    # Continuous warm slatted tongue-and-groove mid-century timber ceiling running along Z
    for x in range(x1, x2 + 1):
        mat = "stripped_oak_log[axis=z]" if x % 2 == 0 else "stripped_jungle_log[axis=z]"
        world.fill(x, y_ceil, z1, x, y_ceil, z2, mat)
    # Gentle sloped eaves transition along left window perimeter (x=3..4 at y=5 top slabs)
    for x in (3, 4):
        mat = "oak_slab[type=top]" if x == 3 else "spruce_slab[type=top]"
        world.fill(x, y_ceil - 1, z1 + 1, x, y_ceil - 1, z2 - 1, mat)

def build_teak_wall_panel(world, x1, x2, y1, y2, z1, z2):
    for x in range(x1, x2 + 1):
        for z in range(z1, z2 + 1):
            mat = "stripped_jungle_log[axis=y]" if (x + z) % 2 == 0 else "stripped_oak_log[axis=y]"
            world.fill(x, y1, z, x, y2, z, mat)

def build_exterior_garden(world):
    # Sunlit exterior lawn & lush deciduous trees visible through the full-height left window wall
    world.fill(0, 0, 0, 1, 0, 15, "grass_block")
    for z in (1, 5, 9, 13):
        world.fill(0, 1, z, 0, 4, z, "oak_log[axis=y]")
        world.fill(0, 3, max(0, z - 1), 1, 5, min(15, z + 1), "oak_leaves[persistent=true]")
    for z in (3, 7, 11):
        world.set_block(1, 1, z, "azalea_leaves[persistent=true]")
        world.set_block(0, 2, z, "flowering_azalea_leaves[persistent=true]")
    for z in (2, 6, 10, 14):
        world.set_block(1, 1, z, "fern")
    world.fill(2, 0, 0, 5, 0, 0, "grass_block")
    world.fill(2, 1, 0, 5, 1, 0, "azalea_leaves[persistent=true]")
    world.fill(2, 3, 0, 4, 4, 0, "oak_leaves[persistent=true]")

def build_window_wall(world):
    # Floor-to-ceiling timber-mullioned glazing along left facade (x=2, z=1..14)
    # and northwest corner window (z=1, x=2..6)
    world.fill(2, 1, 1, 2, 5, 14, "glass")
    world.fill(2, 1, 1, 6, 5, 1, "glass")
    # Dark walnut header fascia beam along window top (y=5)
    world.fill(2, 5, 1, 2, 5, 14, "dark_oak_planks")
    world.fill(2, 5, 1, 7, 5, 1, "dark_oak_planks")
    # Slim vertical dark-wood mullions framing panoramic glass bays
    for z in (1, 4, 8, 12, 14):
        world.fill(2, 1, z, 2, 5, z, "stripped_dark_oak_log[axis=y]")
    world.fill(5, 1, 1, 5, 5, 1, "stripped_dark_oak_log[axis=y]")
    # Low horizontal transom rail near bottom of rear window bay
    world.fill(3, 1, 1, 4, 1, 1, "dark_oak_slab[type=bottom]")

def build_fireplace(world):
    # Iconic monolithic white painted brick chimney mass hovering over hearth (x=7..11, z=1..3)
    world.fill(6, 1, 0, 15, 6, 0, "spruce_planks")
    # Crisp smooth white painted brick hood (`quartz_bricks` = authentic painted white brick!)
    world.fill(7, 3, 1, 11, 5, 3, "quartz_bricks")
    # Cohesive warm sandstone brick hearth & recessed dark firebox (y=1..2)
    world.fill(7, 1, 1, 8, 2, 2, "cut_sandstone")
    world.fill(9, 1, 1, 11, 2, 1, "black_concrete")
    world.fill(11, 1, 2, 11, 2, 2, "cut_sandstone")
    # Stacked glowing hearth firewood logs inside firebox
    world.set_block(9, 1, 2, "campfire[lit=true,facing=south]")
    world.set_block(10, 1, 2, "stripped_oak_log[axis=x]")
    # Sculptural white ceramic vessel on hearth ledge
    world.set_block(8, 1, 3, "flower_pot")

def build_art_and_credenza(world):
    # Warm honey-teak vertical paneled feature wall on back-right (z=1, x=12..14)
    build_teak_wall_panel(world, 12, 14, 1, 5, 1, 1)
    # Vibrant yellow/orange/red/black/green mid-century abstract painting above credenza
    art_rows = [
        ("yellow_concrete", "orange_concrete", "yellow_concrete"),   # y=5
        ("orange_concrete", "black_concrete", "yellow_concrete"),    # y=4
        ("yellow_concrete", "green_terracotta", "orange_concrete"),  # y=3
        ("red_concrete", "green_terracotta", "orange_concrete"),     # y=2
    ]
    for idx, row in enumerate(art_rows):
        y = 5 - idx
        for dx, mat in enumerate(row):
            world.set_block(12 + dx, y, 1, mat)
    # Sleek floating teak credenza below painting (x=12..14, y=1, z=2)
    world.fill(12, 1, 2, 14, 1, 2, "spruce_slab[type=top]")
    world.set_block(12, 2, 2, "black_candle[candles=1,lit=true]")
    world.set_block(14, 2, 2, "potted_fern")

def build_enclosing_east_and_south_walls(world):
    # East wall (x=15, z=1..15): warm teak paneling + refined open mid-century millwork counter/kitchenette
    build_teak_wall_panel(world, 15, 15, 1, 5, 1, 15)
    # Built-in teak counter with recessed backsplash lighting & floating walnut cabinetry (x=14, z=7..13)
    world.fill(14, 1, 7, 14, 1, 13, "spruce_planks")
    world.fill(14, 4, 7, 14, 4, 13, "dark_oak_slab[type=top]")
    world.fill(14, 5, 7, 14, 5, 13, "stripped_oak_log[axis=z]")
    # Clean backsplash with recessed warm under-cabinet light strip
    world.fill(15, 2, 8, 15, 3, 12, "smooth_quartz")
    world.set_block(15, 3, 9, "ochre_froglight")
    world.set_block(15, 3, 11, "ochre_froglight")
    world.set_block(14, 2, 7, "bookshelf")
    world.set_block(14, 2, 13, "bookshelf")
    world.set_block(14, 2, 10, "potted_fern")

    # South wall behind camera (z=15, x=2..14): warm teak wood paneling + architectural mid-century doorway
    build_teak_wall_panel(world, 2, 14, 1, 5, 15, 15)
    world.fill(8, 1, 15, 9, 3, 15, "air")
    world.fill(7, 1, 15, 7, 4, 15, "stripped_dark_oak_log[axis=y]")
    world.fill(10, 1, 15, 10, 4, 15, "stripped_dark_oak_log[axis=y]")
    world.fill(8, 4, 15, 9, 4, 15, "dark_oak_planks")
    # Warm mid-century clerestory transom window above south doorway & framed wall art
    world.fill(8, 5, 15, 9, 5, 15, "glass")
    world.fill(4, 2, 14, 5, 4, 14, "smooth_sandstone")
    world.set_block(4, 3, 14, "orange_terracotta")
    world.set_block(5, 3, 14, "yellow_terracotta")

def build_furniture_cluster(world):
    # Large warm oatmeal woven area rug over dark slate floor (x=4..12, z=4..11)
    for x in range(4, 13):
        for z in range(4, 12):
            is_edge = (x in (4, 12) or z in (4, 11))
            world.set_block(x, 1, z, "light_gray_carpet" if is_edge else "white_carpet")

    # 1. Rear-left low-profile mid-century sofa along window wall (x=4, z=4..7, facing east)
    for z in (4, 5, 6, 7):
        world.set_block(4, 1, z, "spruce_stairs[facing=west,half=bottom]")

    # 2. Foreground-left ULTRA-LOW horizontal dark-brown tufted leather daybed (0.5-block sleek height!)
    # Warm teak slab ends + dark espresso tufted leather slabs (never blocks sightlines!)
    world.fill(5, 1, 10, 8, 1, 10, "dark_oak_slab[type=bottom]")
    world.fill(5, 1, 11, 8, 1, 11, "spruce_slab[type=bottom]")

    # 3. Sleek low-profile Noguchi-style sculptural glass coffee table (x=7..8, z=6..7)
    world.set_block(7, 1, 6, "dark_oak_slab[type=bottom]")
    world.set_block(8, 1, 6, "smooth_quartz_slab[type=bottom]")
    world.set_block(7, 1, 7, "smooth_quartz_slab[type=bottom]")
    world.set_block(8, 1, 7, "dark_oak_slab[type=bottom]")

    # 4. Iconic sculptural red-orange molded plywood accent chair (Eames LCW) near fireplace (x=11, z=5)
    world.set_block(11, 1, 5, "acacia_stairs[facing=east,half=bottom]")

    # 5. Slender vertical mid-century twin-rod floor lamp near left window (x=3, z=8)
    world.set_block(3, 1, 8, "iron_bars")
    world.set_block(3, 2, 8, "lantern[hanging=false]")
    world.set_block(3, 3, 8, "iron_bars")

    # 6. Warm recessed architectural ceiling lights aligned neatly along the slatted ceiling
    for lx, lz in ((6, 5), (10, 8), (6, 12), (12, 11)):
        world.set_block(lx, 6, lz, "ochre_froglight")

def build(world):
    # 1. Dark espresso-charcoal square tile floor across interior (x=2..15, z=0..15, y=0)
    for x in range(2, 16):
        for z in range(0, 16):
            mat = "polished_blackstone" if (x + z) % 2 == 0 else "polished_deepslate"
            world.set_block(x, 0, z, mat)

    # 2. Exterior lush sunlit garden visible outside left floor-to-ceiling windows
    build_exterior_garden(world)

    # 3. Panoramic left window wall & dark walnut mullions
    build_window_wall(world)

    # 4. Monolithic white painted brick fireplace & cohesive warm sandstone hearth
    build_fireplace(world)

    # 5. Warm teak feature wall, floating credenza, and vibrant abstract artwork
    build_art_and_credenza(world)

    # 6. Complete 3D east millwork wall and south entry wall behind camera
    build_enclosing_east_and_south_walls(world)

    # 7. Continuous slatted warm mid-century timber ceiling with sloped left eaves
    build_slatted_ceiling(world, 2, 15, 0, 15, 6)

    # 8. Low-profile mid-century furniture cluster & lighting
    build_furniture_cluster(world)
'''


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


def build_contact_sheet(
    ref_path: Path,
    captures: list[dict],
    out_path: Path,
) -> Path:
    """Create a multi-view comparison sheet: Reference + Reference-Aligned + Interior + Cutaways."""
    thumb_w, thumb_h = 480, 360
    pad = 18
    label_h = 30
    bg = (22, 24, 30)
    fg = (234, 237, 244)
    font = _load_font(16)

    tiles: list[tuple[str, Path]] = [("REFERENCE PHOTO (primary.jpg)", ref_path)]
    for cap in captures:
        tiles.append((f"{cap['role'].upper()} | {cap['name']}", Path(cap["file"])))

    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    canvas = Image.new(
        "RGB",
        (pad + cols * (thumb_w + pad), pad + rows * (thumb_h + label_h + pad)),
        bg,
    )
    draw = ImageDraw.Draw(canvas)

    for idx, (label, img_path) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = pad + c * (thumb_w + pad)
        y0 = pad + r * (thumb_h + label_h + pad)
        draw.text((x0 + 2, y0 + 5), label[:46], fill=fg, font=font)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            ox = x0 + (thumb_w - rgb.width) // 2
            oy = y0 + label_h + (thumb_h - rgb.height) // 2
            canvas.paste(rgb, (ox, oy))

    canvas.save(out_path, format="PNG")
    return out_path


def main() -> None:
    t_start = time.perf_counter()

    # Load task from held-out eval dataset (strict trust boundary!)
    tasks = load_eval_dataset(styles={"mid_century"}, difficulties={"easy"})
    assert len(tasks) == 1 and tasks[0].task_id == "mid_century_easy_living_room"
    task = tasks[0]
    ref_image = task.primary_image_path

    # 1. Initialize isolated VoxelWorld with environment-owned canonical spawn & ref camera
    world = VoxelWorld(
        bounds=BOUNDS,
        max_blocks=MAX_BLOCKS,
        spawn=CANONICAL_SPAWN,
        canonical_reference_camera=CANONICAL_REF_CAMERA,
    )

    # 2. Execute agent procedural program in AST-allowlisted killable worker (NO hollow_box!)
    prog_res = run_program_atomic(world, AGENT_BUILDER_PROGRAM, reset_first=True, timeout_s=3.0)
    assert prog_res.ok, f"Builder program failed: {prog_res.error}"
    print(
        f"[mid_century] Program built {prog_res.total_blocks} blocks in "
        f"{prog_res.exec_ms}ms exec ({prog_res.wall_ms}ms isolated spawn).",
        flush=True,
    )

    # 3. Irreversibly freeze world into immutable WorldSnapshot (Trusted Environment Control)
    snapshot = world.freeze(notes="Mid-century timber-ceiling living room", submitted_by_agent=True)

    # Verify post-freeze mutation rejection invariant
    post_freeze_blocked = False
    try:
        world.set_block(5, 1, 5, "gold_block")
    except WorldFrozenError:
        post_freeze_blocked = True
    assert post_freeze_blocked, "Frozen world MUST reject post-submit mutations!"

    # Export full + cutaway Sponge .schem v2 artifacts
    full_schem = OUT_DIR / "reconstruction.schem"
    cut_schem = OUT_DIR / "reconstruction_cutaway.schem"
    full_bytes = snapshot.export_sponge_schem_v2(full_schem)

    # 4-6. Deterministic + BFS verification, camera planning, Evaluation renders,
    #      AND automatic `comparison_eval_vs_showcase.png` generation via verifier!
    ref_dir = ref_image.parent
    comparison_views = [
        ComparisonViewSpec(
            label="01 — Primary Living Room View (Canonical Reference Angle)",
            reference_image=ref_dir / "primary.jpg",
            shot=RenderShotSpec(
                name="01_primary_living_room",
                pos=(4.4, 2.62, 13.4),
                look_at=(9.2, 2.55, 2.2),
                fov=72.0,
            ),
        ),
        ComparisonViewSpec(
            label="02 — Opposite View: Timber Ceiling, Window Wall & Seating",
            reference_image=ref_dir / "perspective_2.jpg",
            shot=RenderShotSpec(
                name="02_millwork_and_windows",
                pos=(12.2, 2.62, 11.5),
                look_at=(2.8, 2.35, 5.5),
                fov=72.0,
            ),
        ),
        ComparisonViewSpec(
            label="03 — Corner Glazing, Sofa & Exterior Foliage",
            reference_image=ref_dir / "perspective_3.jpg",
            shot=RenderShotSpec(
                name="03_corner_glazing",
                pos=(9.5, 2.62, 9.2),
                look_at=(2.5, 2.35, 2.2),
                fov=72.0,
            ),
        ),
    ]
    verify_bundle = verify_and_render_artifacts(
        snapshot,
        out_dir=OUT_DIR,
        reference_image=ref_image,
        additional_perspectives=task.verifier_private.additional_perspective_paths,
        comparison_views=comparison_views,
        num_interior_views=3,
        enable_showcase_comparison=True,
        showcase_time_of_day=2400,
        eval_renders_subdir="eval_renders",
    )
    det_res = verify_bundle["deterministic"]
    nav = det_res.navigability
    portfolio = verify_bundle["camera_portfolio"]
    render_res = verify_bundle["eval_render"]
    comparison_res = verify_bundle["comparison_eval_vs_showcase"]
    cut_bytes = snapshot.export_sponge_schem_v2(cut_schem, max_y_clip=portfolio.cutaway_y)
    print(
        f"[mid_century] Deterministic: bounds={det_res.bounds_compliant}, "
        f"budget={det_res.budget_compliant} ({det_res.block_count}/{det_res.max_blocks}), "
        f"schema={det_res.schema_valid}, multiblock={det_res.multiblock_integrity_ok}, "
        f"support={det_res.support_integrity_ok}",
        flush=True,
    )
    print(
        f"[mid_century] Navigability BFS ({nav.compute_ms}ms): spawn_valid={nav.spawn_valid}, "
        f"coverage={nav.reachable_coverage_ratio*100:.1f}% "
        f"({nav.reachable_cells}/{nav.total_interior_cells}), "
        f"inaccessible_components={nav.inaccessible_component_count}",
        flush=True,
    )
    print(
        f"[mid_century] Camera planner: valid_interior={portfolio.valid_interior_cameras}, "
        f"cutaway_y={portfolio.cutaway_y}, unique_voxels_covered={portfolio.total_unique_voxels_covered}, "
        f"ref_clear={portfolio.reference_camera_clear}",
        flush=True,
    )
    print(
        f"[mid_century] Rendered {len(render_res.captures)} evaluation views in "
        f"{render_res.total_wall_ms}ms + comparison sheet: {comparison_res.comparison_sheet}",
        flush=True,
    )

    contact_sheet = build_contact_sheet(
        ref_image,
        render_res.captures,
        OUT_DIR / "multi_view_evaluation_sheet.png",
    )

    # 7. Holistic 5-axis Multimodal Judge (trusted side with VerifierPrivateContext!)
    judge_model = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")
    judge = HolisticMultimodalJudge(model=judge_model)
    candidate_views = format_candidate_view_labels(render_res.captures)
    judge_report = judge.evaluate(
        reference_image=ref_image,
        candidate_views=candidate_views,
        verifier_private=task.verifier_private,
        scene_metadata={
            "valid_interior_cameras": portfolio.valid_interior_cameras,
            "reachable_coverage_ratio": nav.reachable_coverage_ratio,
            "inaccessible_component_count": nav.inaccessible_component_count,
            "bounds_compliant": det_res.bounds_compliant,
            "schema_valid": det_res.schema_valid,
        },
    )
    scores = judge_report.evaluation.individual_scores()
    print(
        f"[mid_century] Holistic Judge ({judge_report.judge_model}, {judge_report.latency_s}s): "
        f"{json.dumps(scores)}",
        flush=True,
    )

    # Record ALL individual metrics without committing production RL reward weights
    report = {
        "task_id": task.task_id,
        "title": task.verifier_private.title,
        "note": "Individual component metrics reported directly; shared pipeline & RL reward weights remain deferred.",
        "agent_interface": {
            "mode": "primitives_only_sandboxed_program",
            "macros_exposed": [],
            "exec_ms": prog_res.exec_ms,
            "wall_ms": prog_res.wall_ms,
            "blocks_placed": prog_res.total_blocks,
            "post_freeze_mutation_blocked": post_freeze_blocked,
        },
        "schematic_exports": {
            "full_schem": str(full_schem),
            "full_bytes": len(full_bytes),
            "cutaway_schem": str(cut_schem),
            "cutaway_bytes": len(cut_bytes),
            "cutaway_y": portfolio.cutaway_y,
        },
        "deterministic": det_res.to_dict(),
        "camera_portfolio": portfolio.to_diagnostics_dict(),
        "rendering": {
            "backend": render_res.backend,
            "license_note": render_res.license_note,
            "total_wall_ms": render_res.total_wall_ms,
            "captures": render_res.captures,
            "contact_sheet": str(contact_sheet),
            "comparison_eval_vs_showcase": comparison_res.to_dict(),
            "errors": render_res.errors,
        },
        "multimodal_judge": judge_report.to_dict(),
        "total_wall_s": round(time.perf_counter() - t_start, 3),
    }
    report_path = OUT_DIR / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[mid_century] Saved full evaluation report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
