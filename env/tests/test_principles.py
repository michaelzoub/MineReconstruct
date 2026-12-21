"""Comprehensive verification suite for all 6 MineReconstruct core design principles.

Covers:
1. Minimal, Primitive Agent Interface (no hollow_box/macros, AST sandbox, killable worker, atomic rollback)
2. Trusted Environment Control (irreversible freeze, WorldSnapshot immutability, trusted camera planner, anti-clipping, frustum guards, fallback)
3. Holistic Multi-View Multimodal Evaluation (5-axis schema, per-view observations before scores, anti-facade prompt, verifier-private isolation)
4. Minecraft-Accurate Deterministic Verification (0.6x1.8x0.6 player hitbox, slabs, oriented stairs, carpets, doors, trapdoors, 1.5m fences, jump headroom, safe/unsafe drops, diagonal anti-corner-clipping, interior vs roof/exterior, schema/multiblock/support checks)
5. Benchmark & RL Alignment with Deferred Shared Pipeline (no premature unified pipeline or committed RL reward weights; individual metrics exposed)
6. Simplicity & Rollout Isolation (independent isolated worlds, fast deterministic execution)
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

from mine_reconstruct import (
    BuildBounds,
    CameraPose,
    CandidateViewImage,
    HolisticJudgeEvaluation,
    MineReconstructState,
    MineReconstructTask,
    MineReconstructTaskConfig,
    MineReconstructTaskset,
    MineReconstructTasksetConfig,
    MineReconstructToolset,
    MineReconstructToolsetConfig,
    PrimitiveWorldFacade,
    SandboxViolation,
    VoxelWorld,
    WorldConstraintError,
    WorldFrozenError,
    build_judge_messages,
    compute_navigability_bfs,
    evaluate_camera_frustum,
    has_camera_clearance,
    load_eval_dataset,
    plan_evaluation_cameras,
    run_program_atomic,
    static_check_program,
    verify_deterministic,
)
import mine_reconstruct


# ── Helpers to construct clean architectural test scenes using ONLY primitives ──

def _bounds(min_x: int, max_x: int, min_y: int, max_y: int, min_z: int, max_z: int) -> BuildBounds:
    return BuildBounds(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y, min_z=min_z, max_z=max_z)


def _build_room_primitives(
    world: VoxelWorld,
    x1: int,
    y1: int,
    z1: int,
    x2: int,
    y2: int,
    z2: int,
    *,
    floor: str = "oak_planks",
    wall: str = "stone_bricks",
    ceiling: str = "spruce_planks",
) -> None:
    world.fill(x1, y1, z1, x2, y1, z2, floor)
    world.fill(x1, y2, z1, x2, y2, z2, ceiling)
    world.fill(x1, y1 + 1, z1, x2, y2 - 1, z1, wall)
    world.fill(x1, y1 + 1, z2, x2, y2 - 1, z2, wall)
    world.fill(x1, y1 + 1, z1, x1, y2 - 1, z2, wall)
    world.fill(x2, y1 + 1, z1, x2, y2 - 1, z2, wall)


# ── Principle 1: Minimal, Primitive Agent Interface ──────────────────────────────

def test_p1_no_high_level_macros_on_world_or_facade() -> None:
    forbidden_macros = (
        "hollow_box",
        "build_room",
        "build_wall",
        "place_furniture",
        "auto_roof",
        "cylinder",
        "sphere",
        "brush",
    )
    world = VoxelWorld(_bounds(0, 9, 0, 7, 0, 9))
    facade = PrimitiveWorldFacade(world)
    for name in forbidden_macros:
        assert not hasattr(world, name), f"VoxelWorld must not expose macro '{name}'"
        assert not hasattr(facade, name), f"PrimitiveWorldFacade must not expose macro '{name}'"
        assert not hasattr(MineReconstructToolset, name), f"Toolset must not expose macro '{name}'"

    # Verify AST sandbox rejects calling hollow_box even if agent tries
    try:
        static_check_program("def build(world):\n    world.hollow_box(0,0,0,5,5,5,'stone','stone','stone')\n")
    except SandboxViolation:
        pass
    else:
        raise AssertionError("Sandbox MUST reject world.hollow_box")


def test_p1_agent_writes_own_procedural_abstractions_and_atomic_rollback() -> None:
    world = VoxelWorld(_bounds(0, 11, 0, 7, 0, 11), max_blocks=1000)

    # Agent defines its own procedural room_shell + pillar helpers using ONLY set_block & fill
    prog = """
def make_shell(world, x1, y1, z1, x2, y2, z2, floor, wall, ceil):
    world.fill(x1, y1, z1, x2, y1, z2, floor)
    world.fill(x1, y2, z1, x2, y2, z2, ceil)
    for y in range(y1 + 1, y2):
        world.fill(x1, y, z1, x2, y, z1, wall)
        world.fill(x1, y, z2, x2, y, z2, wall)
        world.fill(x1, y, z1, x1, y, z2, wall)
        world.fill(x2, y, z1, x2, y, z2, wall)

def build(world):
    make_shell(world, 0, 0, 0, 9, 5, 9, "oak_planks", "stone_bricks", "spruce_planks")
    world.set_block(4, 4, 4, "lantern[hanging=true]")
"""
    res = run_program_atomic(world, prog, timeout_s=3.0)
    assert res.ok, res.error
    blocks_before = dict(world.blocks)
    assert len(blocks_before) > 150
    assert world.get_block(4, 4, 4) == "minecraft:lantern[hanging=true]"

    # Mid-program failure (out-of-bounds after mutating valid block) MUST roll back atomically!
    failing_prog = """
def build(world):
    world.set_block(2, 1, 2, "gold_block")
    world.set_block(99, 1, 99, "stone")
"""
    fail_res = run_program_atomic(world, failing_prog, timeout_s=3.0)
    assert not fail_res.ok
    assert fail_res.error_kind == "out_of_bounds"
    assert dict(world.blocks) == blocks_before
    assert world.get_block(2, 1, 2) == "minecraft:air"
    assert world.violations["out_of_bounds_attempts"] == 1
    assert world.violations["program_error_count"] == 1


def test_builder_accepts_diagnostic_print() -> None:
    world = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7), max_blocks=50)
    program = """def build(world):
    world.set_block(1, 0, 1, 'stone')
    print("Build complete!", world.block_count, flush=True)
"""
    result = run_program_atomic(world, program, timeout_s=3.0)
    assert result.ok and world.block_count == 1


def test_p1_sandbox_security_and_timeout_kill() -> None:
    world = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7), max_blocks=50)
    attacks = [
        'def build(world):\n    print(open("secret"))\n',
        'def build(world):\n    print("text", file=world)\n',
        "import os\ndef build(world):\n    os.system('echo hi')\n",
        "def build(world):\n    x = ().__class__.__bases__\n",
        'def build(world):\n    s = "{0.__class__}".format(world)\n',
        'def build(world):\n    open("/etc/passwd")\n',
        "def build(world):\n    world._world.clear()\n",
        'def build(world):\n    world.set_block(1, 1, 1, "not_a_real_mc_block")\n',
        'def build(world):\n    world.set_block(1, 1, 1, "oak_stairs[facing=diagonal]")\n',
        'def build(world):\n    world.fill(0, 0, 0, 7, 5, 7, "stone")\n',
    ]
    for code in attacks:
        r = run_program_atomic(world, code, timeout_s=2.0)
        assert not r.ok, f"Attack unexpectedly succeeded: {code}"
        assert world.block_count == 0

    # Infinite loop hard kill inside spawned worker
    inf = run_program_atomic(world, "def build(world):\n    while True:\n        pass\n", timeout_s=0.35)
    assert not inf.ok
    assert inf.error_kind == "timeout"
    assert world.block_count == 0


# ── Principle 2: Trusted Environment Control ──────────────────────────────────

def test_p2_irreversible_freeze_and_toolset_post_submit_rejection() -> None:
    cfg = MineReconstructToolsetConfig(
        bounds=_bounds(0, 7, 0, 5, 0, 7),
        max_blocks=256,
        spawn=(3, 1, 5),
        enable_preview=True,
        max_preview_calls=2,
    )
    ts = MineReconstructToolset(cfg)
    state = ts.state

    r1 = json.loads(ts.set_block(3, 0, 5, "oak_planks"))
    assert r1["ok"] is True

    r_sub = json.loads(ts.submit("final build"))
    assert r_sub["ok"] is True
    assert r_sub["frozen"] is True
    assert state.frozen is True
    assert state.submitted is True

    # Every mutation tool MUST reject post-freeze mutations!
    r_set = json.loads(ts.set_block(4, 0, 5, "stone"))
    assert r_set["ok"] is False
    r_fill = json.loads(ts.fill(0, 0, 0, 2, 0, 2, "stone"))
    assert r_fill["ok"] is False
    r_prog = json.loads(ts.run_program('def build(world):\n    world.set_block(1,1,1,"stone")\n'))
    assert r_prog["ok"] is False
    assert r_prog["error_kind"] == "world_frozen"
    assert state.post_freeze_mutation_attempts == 3
    assert len(state.blocks) == 1

    # WorldSnapshot must be immutable
    w = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7))
    w.set_block(1, 0, 1, "stone")
    snap = w.freeze()
    try:
        snap.blocks[(2, 0, 2)] = "minecraft:stone"  # type: ignore[index]
    except TypeError:
        pass
    else:
        raise AssertionError("WorldSnapshot.blocks must be immutable")


def test_sparse_high_blocks_remain_visible_without_a_ceiling() -> None:
    for count in (1, 7, 8):
        world = VoxelWorld(_bounds(0, 11, 0, 6, 0, 11), max_blocks=1000, spawn=(5, 1, 9))
        world.fill(1, 6, 1, count, 6, 1, "stone")
        portfolio = plan_evaluation_cameras(world.freeze(), num_interior_views=3)
        assert portfolio.cutaway_y == (6 if count < 8 else 5)


def test_p2_trusted_camera_planner_coverage_anti_clipping_and_fallback() -> None:
    # A. Furnished room with central pillar -> valid interior cameras with 0 clipping/occlusion
    b = _bounds(0, 11, 0, 6, 0, 11)
    spawn = (5, 1, 9)
    ref_cam = CameraPose(pos=(5.5, 2.62, 9.5), look_at=(5.5, 2.4, 1.0), fov=72.0)
    w = VoxelWorld(b, max_blocks=2000, spawn=spawn, canonical_reference_camera=ref_cam)
    _build_room_primitives(w, 0, 0, 0, 11, 6, 11)
    # Add interior pillar and bookshelves
    w.fill(5, 1, 5, 5, 5, 5, "stone_bricks")
    w.fill(1, 1, 1, 4, 3, 1, "bookshelf")
    snap = w.freeze()

    # Clearance check rejects camera inside/too close to pillar
    assert not has_camera_clearance(snap, (5.5, 2.5, 5.5))
    assert not has_camera_clearance(snap, (4.8, 2.5, 5.5), min_clearance=0.35)
    assert has_camera_clearance(snap, (3.5, 2.62, 8.5), min_clearance=0.35)

    # Frustum occlusion check detects staring straight at pillar
    stare = evaluate_camera_frustum(snap, (4.4, 2.5, 5.5), (5.5, 2.5, 5.5))
    assert stare.near_occlusion_ratio > 0.30

    portfolio = plan_evaluation_cameras(snap, num_interior_views=3)
    assert portfolio.reference_camera_clear is True
    assert portfolio.valid_interior_cameras == 3
    assert portfolio.fallback_triggered is False
    assert portfolio.cameras[0].pos == ref_cam.pos
    assert portfolio.cameras[0].look_at == ref_cam.look_at
    assert portfolio.cutaway_y == 5  # inferred below y=6 ceiling without agent input
    for cam in portfolio.cameras:
        if cam.role == "interior_coverage":
            assert cam.clearance_ok is True
            assert cam.near_occlusion_ratio <= 0.30
            assert cam.void_escape_ratio <= 0.65

    # B. Completely solid cube -> graceful fallback with valid_interior_cameras == 0 (never crashes!)
    w_solid = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7), max_blocks=1000, spawn=(3, 1, 5))
    w_solid.fill(0, 0, 0, 7, 5, 7, "stone")
    snap_solid = w_solid.freeze()
    p_solid = plan_evaluation_cameras(snap_solid, num_interior_views=3)
    assert p_solid.valid_interior_cameras == 0
    assert p_solid.fallback_triggered is True
    assert any(c.role == "top_down_cutaway" for c in p_solid.cameras)
    assert any(c.role == "isometric_cutaway" for c in p_solid.cameras)


# ── Principle 3: Holistic Multi-View Multimodal Evaluation ─────────────────────

def test_p3_holistic_5_axis_judge_schema_and_prompt_holism() -> None:
    # Verify Pydantic enforces all 5 dimensions & per_view_observations
    ev = HolisticJudgeEvaluation(
        per_view_observations=[
            {"view_label": "REFERENCE-ALIGNED", "observation": "Front wall matches."},
            {"view_label": "TOP-DOWN CUTAWAY", "observation": "Missing back wall and empty rear."},
        ],
        strengths=["Front wall materials align"],
        defects=["Single-viewpoint facade missing back wall and ceiling"],
        detected_failure_modes=["single_viewpoint_facade", "missing_back_wall"],
        compositional_fidelity=4.0,
        spatial_interpretation=2.5,
        visual_architectural_similarity=5.0,
        completeness=2.0,
        multi_view_coherence=2.0,
        rationale="Potemkin facade fails on alternate interior and cutaway perspectives.",
    )
    scores = ev.individual_scores()
    assert set(scores.keys()) == {
        "compositional_fidelity",
        "spatial_interpretation",
        "visual_architectural_similarity",
        "completeness",
        "multi_view_coherence",
    }

    # Verify prompt explicitly enforces holistic evaluation and penalizes facades/empty boxes
    eval_tasks = load_eval_dataset()
    t0 = eval_tasks[0]
    with tempfile.TemporaryDirectory() as tmp:
        # Use existing primary image as dummy rendered views to verify message assembly
        views = [
            CandidateViewImage("REFERENCE-ALIGNED (01)", t0.primary_image_path, "reference_aligned"),
            CandidateViewImage("INTERIOR COVERAGE VIEW 1 (02)", t0.primary_image_path, "interior_coverage"),
            CandidateViewImage("TOP-DOWN CUTAWAY (03)", t0.primary_image_path, "top_down_cutaway"),
        ]
        msgs = build_judge_messages(
            reference_image=t0.primary_image_path,
            candidate_views=views,
            verifier_private=t0.verifier_private,
        )
        sys_text = msgs[0]["content"]
        assert "DO NOT disproportionately reward the REFERENCE-ALIGNED view" in sys_text
        assert "Potemkin / billboard" in sys_text
        assert "per_view_observations" in sys_text
        assert "completeness" in sys_text
        assert "multi_view_coherence" in sys_text
        # Confirm per_view_observations appears BEFORE numeric score keys in JSON template
        assert sys_text.index('"per_view_observations"') < sys_text.index('"compositional_fidelity"')
        # Confirm verifier-private criteria are included ONLY in trusted judge prompt
        assert t0.verifier_private.evaluation_criteria[0] in sys_text


# ── Principle 4: Minecraft-Accurate Deterministic Verification ──────────────────

def test_p4_minecraft_accurate_navigability_obstacles() -> None:
    # 1. Oriented stairs: smooth ascent with low ceiling vs blocked jump without stair
    b = _bounds(0, 11, 0, 7, 0, 5)
    w = VoxelWorld(b, max_blocks=2000, spawn=(1, 1, 2))
    _build_room_primitives(w, 0, 0, 0, 11, 6, 5)
    # Build raised platform at x=5..10 (floor y=1, standable y=2 -> h=2.0)
    w.fill(5, 1, 1, 10, 1, 4, "oak_planks")
    # Partition wall at x=4 with 1-wide stair opening at z=2
    w.fill(4, 1, 1, 4, 5, 4, "stone_bricks")
    w.fill(4, 1, 2, 4, 4, 2, "air")
    # Place oriented bottom stair facing east at (4, 1, 2)
    w.set_block(4, 1, 2, "oak_stairs[facing=east,half=bottom]")
    snap_stair = w.freeze()
    nav_stair = compute_navigability_bfs(snap_stair)
    assert nav_stair.spawn_valid is True
    assert (6, 2, 2) in nav_stair.reachable_nodes, "Player must ascend oriented stairs onto raised platform"
    assert nav_stair.inaccessible_component_count == 0
    assert nav_stair.reachable_coverage_ratio == 1.0
    # Roof at y=7 should NOT be counted as unreachable interior!
    assert all(n[1] < 6 for n in nav_stair.interior_nodes)

    # 2. Low headroom on bottom slab: standing on bottom slab (h=1.5) with ceiling at y=3 (3.0) => 1.5m < 1.8m -> BLOCKED!
    w_slab = VoxelWorld(_bounds(0, 9, 0, 5, 0, 5), max_blocks=1000, spawn=(1, 1, 2))
    _build_room_primitives(w_slab, 0, 0, 0, 9, 4, 5)
    w_slab.fill(4, 1, 1, 4, 3, 4, "stone_bricks")
    w_slab.fill(4, 1, 2, 4, 2, 2, "air")
    # Put bottom slab at (4,1,2) AND ceiling block at (4,3,2) -> headroom = 3.0 - 1.5 = 1.5m < 1.8m!
    w_slab.set_block(4, 1, 2, "oak_slab[type=bottom]")
    w_slab.set_block(4, 3, 2, "stone_bricks")
    nav_slab = compute_navigability_bfs(w_slab.freeze())
    assert (6, 1, 2) not in nav_slab.reachable_nodes, "1.5m headroom above bottom slab must block 1.8m player"
    assert nav_slab.inaccessible_component_count >= 1

    # 3. 1.5m Fence cannot be jumped over (1.5 > 1.25)
    w_fence = VoxelWorld(_bounds(0, 9, 0, 6, 0, 5), max_blocks=1000, spawn=(1, 1, 2))
    _build_room_primitives(w_fence, 0, 0, 0, 9, 6, 5)
    w_fence.fill(4, 1, 1, 4, 1, 4, "oak_fence")
    nav_fence = compute_navigability_bfs(w_fence.freeze())
    assert (7, 1, 2) not in nav_fence.reachable_nodes, "1.5m fence must block player jumping over"

    # 4. Operable wooden door (passable) vs closed iron door (blocked!)
    w_door = VoxelWorld(_bounds(0, 9, 0, 5, 0, 5), max_blocks=1000, spawn=(1, 1, 2))
    _build_room_primitives(w_door, 0, 0, 0, 9, 5, 5)
    w_door.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w_door.set_block(4, 1, 2, "oak_door[facing=east,half=lower,open=false]")
    w_door.set_block(4, 2, 2, "oak_door[facing=east,half=upper,open=false]")
    nav_wood = compute_navigability_bfs(w_door.freeze())
    assert (7, 1, 2) in nav_wood.reachable_nodes, "Player-operable wooden door must be passable"

    w_iron = VoxelWorld(_bounds(0, 9, 0, 5, 0, 5), max_blocks=1000, spawn=(1, 1, 2))
    _build_room_primitives(w_iron, 0, 0, 0, 9, 5, 5)
    w_iron.fill(4, 1, 1, 4, 4, 4, "stone_bricks")
    w_iron.set_block(4, 1, 2, "iron_door[facing=east,half=lower,open=false]")
    w_iron.set_block(4, 2, 2, "iron_door[facing=east,half=upper,open=false]")
    nav_iron = compute_navigability_bfs(w_iron.freeze())
    assert (7, 1, 2) not in nav_iron.reachable_nodes, "Closed iron door must block player"

    # 5. Diagonal corner-pinch anti-clipping
    w_diag = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7), max_blocks=1000, spawn=(1, 1, 1))
    _build_room_primitives(w_diag, 0, 0, 0, 7, 5, 7)
    # Build checkerboard diagonal wall splitting (1..2, 1..2) from (3..6, 3..6) touching only diagonally at (3,3)
    w_diag.fill(3, 1, 1, 3, 4, 2, "stone_bricks")
    w_diag.fill(1, 1, 3, 2, 4, 3, "stone_bricks")
    # Also block around the outside so ONLY diagonal corner (2,1,2)->(3,1,3) could connect them
    w_diag.fill(3, 1, 4, 3, 4, 6, "stone_bricks")
    w_diag.fill(4, 1, 3, 6, 4, 3, "stone_bricks")
    # Now (2,1,2) and (3,1,3) are diagonally adjacent, with solid walls at (3,1,2) and (2,1,3)!
    nav_diag = compute_navigability_bfs(w_diag.freeze())
    assert (3, 1, 3) not in nav_diag.reachable_nodes, "Diagonal corner clipping through solid corners must be blocked"

    # 6. Jump-apex headroom trap: 1-block climb with ceiling at y=3 over source -> blocked!
    w_jump = VoxelWorld(_bounds(0, 9, 0, 6, 0, 5), max_blocks=1000, spawn=(1, 1, 2))
    _build_room_primitives(w_jump, 0, 0, 0, 9, 6, 5)
    w_jump.fill(5, 1, 1, 8, 1, 4, "oak_planks")  # 1-block high ledge at x=5 (h=2.0)
    # Low ceiling at y=3 above x=1..4 -> only 2m high over lower floor (blocks jumping to h=2.0!)
    w_jump.fill(1, 3, 1, 4, 3, 4, "stone_bricks")
    nav_jump_blocked = compute_navigability_bfs(w_jump.freeze())
    assert (6, 2, 2) not in nav_jump_blocked.reachable_nodes, "Jump step-up under 2-high ceiling must be blocked"

    # 7. Safe drop (-3 blocks ok) vs unsafe drop (-4 blocks blocked)
    w_drop = VoxelWorld(_bounds(0, 9, 0, 8, 0, 5), max_blocks=2000, spawn=(2, 5, 2))
    _build_room_primitives(w_drop, 0, 0, 0, 9, 8, 5)
    w_drop.fill(1, 1, 1, 4, 4, 4, "stone_bricks")  # Upper ledge at y=4 (standable y=5, h=5.0) -> drop of -4 to y=1!
    nav_unsafe = compute_navigability_bfs(w_drop.freeze())
    assert (6, 1, 2) not in nav_unsafe.reachable_nodes, "-4 block drop must be rejected as unsafe"

    w_safe = VoxelWorld(_bounds(0, 9, 0, 8, 0, 5), max_blocks=2000, spawn=(2, 4, 2))
    _build_room_primitives(w_safe, 0, 0, 0, 9, 8, 5)
    w_safe.fill(1, 1, 1, 4, 3, 4, "stone_bricks")  # Upper ledge at y=3 (standable y=4, h=4.0) -> drop of -3 to y=1!
    nav_safe = compute_navigability_bfs(w_safe.freeze())
    assert (6, 1, 2) in nav_safe.reachable_nodes, "-3 block drop must be allowed"


def test_p4_multiblock_and_support_integrity() -> None:
    w = VoxelWorld(_bounds(0, 7, 0, 6, 0, 7), max_blocks=1000, spawn=(3, 1, 5))
    _build_room_primitives(w, 0, 0, 0, 7, 5, 7)
    # Floating carpet at y=2 (air at y=1), floating hanging lantern at y=3 (air at y=4), half door without upper
    w.set_block(2, 2, 2, "red_carpet")
    w.set_block(4, 3, 4, "lantern[hanging=true]")
    w.set_block(3, 1, 0, "oak_door[facing=north,half=lower]")
    res = verify_deterministic(w.freeze())
    assert res.bounds_compliant is True
    assert res.budget_compliant is True
    assert res.schema_valid is True
    assert res.multiblock_integrity_ok is False
    assert res.support_integrity_ok is False
    assert len(res.multiblock_issues) == 1
    assert len(res.support_issues) == 2


# ── Principle 5: Deferred Shared Pipeline & Benchmark/RL Alignment ────────────

def test_p5_deferred_shared_pipeline_no_premature_aggregator() -> None:
    # Ensure no premature EvaluationPipeline or committed reward aggregator exists in package
    assert not hasattr(mine_reconstruct, "EvaluationPipeline")
    assert not hasattr(mine_reconstruct, "REWARD_WEIGHTS")
    assert not hasattr(mine_reconstruct, "aggregate_reward")

    # Individual metrics are cleanly exposed on MineReconstructTask
    taskset = MineReconstructTaskset(MineReconstructTasksetConfig(split="scaffold", num_samples=1))
    task = next(taskset.load())
    assert isinstance(task, MineReconstructTask)
    for metric_name in (
        "block_count",
        "submitted",
        "frozen",
        "tool_calls",
        "violation_attempts",
        "reachable_coverage_ratio",
        "inaccessible_component_count",
        "spawn_valid",
        "deterministic_schema_valid",
    ):
        assert hasattr(task, metric_name), f"Missing individual metric hook '{metric_name}'"


# ── Principle 6: Simplicity & Rollout Isolation ───────────────────────────────

def test_p6_rollout_isolation() -> None:
    w1 = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7))
    w2 = VoxelWorld(_bounds(0, 7, 0, 5, 0, 7))
    w1.set_block(2, 1, 2, "gold_block")
    assert w2.get_block(2, 1, 2) == "minecraft:air"
    assert w1.block_count == 1 and w2.block_count == 0


def test_comparison_sheet_composer_handles_eval_and_showcase() -> None:
    from PIL import Image
    from mine_reconstruct import (
        ComparisonViewSpec,
        RenderShotSpec,
        build_eval_vs_showcase_sheet,
        render_comparison_eval_vs_showcase,
        verify_and_render_artifacts,
    )

    assert callable(render_comparison_eval_vs_showcase)
    assert callable(verify_and_render_artifacts)

    with tempfile.TemporaryDirectory(prefix="mr_cmp_test_") as tmp:
        tmp_dir = Path(tmp)
        eval_dir = tmp_dir / "comparison_evaluation"
        showcase_dir = tmp_dir / "comparison_showcase"
        eval_dir.mkdir()
        showcase_dir.mkdir()

        ref_png = tmp_dir / "ref.png"
        ev_png = eval_dir / "01_view.png"
        sc_png = showcase_dir / "01_view.png"
        Image.new("RGB", (600, 800), (40, 80, 120)).save(ref_png)
        Image.new("RGB", (800, 600), (120, 80, 40)).save(ev_png)
        Image.new("RGB", (1920, 1080), (40, 120, 80)).save(sc_png)

        out_png = tmp_dir / "comparison_eval_vs_showcase.png"
        views = [
            ComparisonViewSpec(
                label="01 — Primary View",
                reference_image=ref_png,
                shot=RenderShotSpec(name="01_view", pos=(3.0, 2.5, 6.0), look_at=(3.0, 2.5, 1.0)),
            )
        ]
        result = build_eval_vs_showcase_sheet(
            views,
            eval_dir=eval_dir,
            showcase_dir=showcase_dir,
            out_path=out_png,
            include_showcase=True,
            row_h=240,
        )
        assert result == out_png and out_png.exists()
        with Image.open(out_png) as im:
            # 3 columns (ref + eval + showcase) side-by-side at row_h=240
            assert im.width > 800 and im.height >= 240


def test_decorative_entities_and_rcon_summon() -> None:
    world = VoxelWorld(_bounds(0, 11, 0, 7, 0, 11), max_blocks=500, max_entities=16)

    prog = """
def build(world):
    world.fill(0, 0, 0, 9, 0, 9, "oak_planks")
    world.fill(0, 1, 0, 9, 5, 0, "quartz_block")
    world.place_entity("painting", 4, 3, 1, facing="south", properties={"variant": "courbet"})
    world.place_entity("glow_item_frame", 6, 3, 1, facing="south", properties={"item": "clock", "rotation": 2})
    world.place_entity("armor_stand", 2.5, 1.0, 2.5, facing="south", properties={"head_item": "carved_pumpkin"})
    world.place_entity("block_display", 5.5, 1.0, 5.5, properties={"block_state": "gold_block", "scale": [0.4, 0.8, 0.4]})
    world.place_entity("item_display", 7.5, 2.0, 5.5, properties={"item": "flower_pot", "scale": 0.7})
    world.place_entity("text_display", 4.5, 4.5, 1.1, facing="south", properties={"text": "Gallery Hall"})
"""
    res = run_program_atomic(world, prog, timeout_s=3.0)
    assert res.ok, res.error
    assert res.total_entities == 6
    assert world.entity_count == 6

    # Reject disallowed mob/dangerous entities & roll back atomically!
    bad = run_program_atomic(
        world,
        'def build(world):\n    world.place_entity("creeper", 4, 1, 4)\n',
        timeout_s=2.0,
    )
    assert not bad.ok and bad.error_kind == "invalid_entity"
    assert world.entity_count == 6

    bad_oob = run_program_atomic(
        world,
        'def build(world):\n    world.place_entity("painting", 99, 2, 2, facing="south")\n',
        timeout_s=2.0,
    )
    assert not bad_oob.ok and bad_oob.error_kind == "out_of_bounds"
    assert world.entity_count == 6

    # Freeze and verify RCON /summon output + post-freeze rejection
    snap = world.freeze(submitted_by_agent=True)
    assert snap.entity_count == 6
    cmds = snap.to_rcon_entity_commands(origin=(0, -60, 0))
    assert len(cmds) == 6
    assert any("summon minecraft:painting 4 -57 1" in c and 'variant:"minecraft:courbet"' in c for c in cmds)
    assert any("summon minecraft:glow_item_frame 6 -57 1" in c and 'id:"minecraft:clock"' in c for c in cmds)
    assert any("summon minecraft:armor_stand 2.500 -59.000 2.500" in c for c in cmds)
    assert any("summon minecraft:block_display 5.500 -59.000 5.500" in c for c in cmds)
    assert any("summon minecraft:item_display 7.500 -58.000 5.500" in c for c in cmds)
    assert any("summon minecraft:text_display 4.500 -55.500 1.100" in c and "Gallery Hall" in c for c in cmds)

    try:
        world.place_entity("painting", 2, 2, 1, facing="south")
    except WorldFrozenError:
        pass
    else:
        raise AssertionError("Frozen world MUST reject place_entity")

    # Verify MCP toolset exposes mc_place_entity cleanly
    cfg = MineReconstructToolsetConfig(bounds=_bounds(0, 7, 0, 5, 0, 7), max_entities=4)
    ts = MineReconstructToolset(cfg)
    r = json.loads(ts.place_entity("painting", 2, 2, 1, facing="south", properties={"variant": "sunset"}))
    assert r["ok"] is True and r["entity_count"] == 1
    assert len(ts.state.entities) == 1
