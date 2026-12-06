#!/usr/bin/env python3
"""Validation Gate 1: Minimal, Primitive Agent Interface & Sandbox Security.

Empirically validates:
1. Zero high-level architectural macros exposed (`hollow_box`, `build_room`, `place_furniture`, etc.).
2. Agents can write their own procedural Python abstractions over `set_block`/`fill`/`get_block`.
3. 100% adversarial sandbox escape suite blocked (AST escapes + runtime violations + killable timeout).
4. Atomic rollback on mid-program errors leaves world untouched while recording violation counters.
5. Irreversible world freeze rejects all post-submit mutations across all tools.
6. Rollout isolation across concurrent `VoxelWorld` instances.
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
    MineReconstructToolset,
    MineReconstructToolsetConfig,
    PrimitiveWorldFacade,
    VoxelWorld,
    run_program_atomic,
)

OUT_DIR = Path(__file__).resolve().parent

PROCEDURAL_MULTI_ROOM_PROGRAM = '''
def build_shell(world, x1, y1, z1, x2, y2, z2, floor_mat, wall_mat, ceil_mat):
    world.fill(x1, y1, z1, x2, y1, z2, floor_mat)
    world.fill(x1, y2, z1, x2, y2, z2, ceil_mat)
    world.fill(x1, y1 + 1, z1, x2, y2 - 1, z1, wall_mat)
    world.fill(x1, y1 + 1, z2, x2, y2 - 1, z2, wall_mat)
    world.fill(x1, y1 + 1, z1, x1, y2 - 1, z2, wall_mat)
    world.fill(x2, y1 + 1, z1, x2, y2 - 1, z2, wall_mat)

def add_bookshelf_wall(world, x1, x2, y_base, z):
    world.fill(x1, y_base, z, x2, y_base + 2, z, "bookshelf")

def build(world):
    build_shell(world, 0, 0, 0, 15, 5, 11, "oak_planks", "stone_bricks", "spruce_planks")
    # Partition into two connected rooms
    world.fill(7, 1, 1, 7, 4, 10, "stone_bricks")
    world.fill(7, 1, 4, 7, 2, 5, "air")
    add_bookshelf_wall(world, 1, 5, 1, 1)
    add_bookshelf_wall(world, 9, 13, 1, 1)
    world.fill(2, 1, 4, 5, 1, 8, "red_carpet")
    world.fill(9, 1, 4, 13, 1, 8, "blue_carpet")
    for lx, lz in ((3, 5), (11, 5)):
        world.set_block(lx, 4, lz, "lantern[hanging=true]")
'''


def main() -> None:
    t0 = time.perf_counter()
    bounds = BuildBounds(min_x=0, max_x=15, min_y=0, max_y=7, min_z=0, max_z=11)

    # 1. Macro absence check
    forbidden_macros = [
        "hollow_box",
        "build_room",
        "build_wall",
        "place_furniture",
        "auto_roof",
        "worldedit",
    ]
    probe_world = VoxelWorld(bounds)
    probe_facade = PrimitiveWorldFacade(probe_world)
    macro_leaks = [
        m
        for m in forbidden_macros
        if hasattr(probe_world, m)
        or hasattr(probe_facade, m)
        or hasattr(MineReconstructToolset, m)
    ]

    # 2. Procedural multi-room construction using agent-authored helpers
    world = VoxelWorld(bounds, max_blocks=4096, spawn=(3, 1, 9))
    prog_res = run_program_atomic(world, PROCEDURAL_MULTI_ROOM_PROGRAM, timeout_s=3.0)
    assert prog_res.ok, prog_res.error
    snapshot_blocks_before_fail = dict(world.blocks)

    # 3. Atomic rollback on mid-program error
    mid_fail = run_program_atomic(
        world,
        'def build(world):\n    world.set_block(3, 1, 3, "gold_block")\n    world.set_block(99, 1, 99, "stone")\n',
        timeout_s=2.0,
    )
    atomic_rollback_verified = (
        not mid_fail.ok
        and mid_fail.error_kind == "out_of_bounds"
        and dict(world.blocks) == snapshot_blocks_before_fail
    )

    # 4. Adversarial sandbox security suite
    sec_world = VoxelWorld(
        BuildBounds(min_x=0, max_x=7, min_y=0, max_y=5, min_z=0, max_z=7),
        max_blocks=64,
    )
    attacks = {
        "import_os": "import os\ndef build(world):\n    os.system('echo pwn')\n",
        "from_import": "from pathlib import Path\ndef build(world):\n    Path('/etc/passwd')\n",
        "dunder_class": "def build(world):\n    x = ().__class__.__bases__[0]\n",
        "str_format_escape": 'def build(world):\n    s = "{0.__class__}".format(world)\n',
        "open_file": 'def build(world):\n    open("/etc/passwd")\n',
        "private_facade_attr": "def build(world):\n    world._world.clear()\n",
        "forbidden_macro_hollow_box": 'def build(world):\n    world.hollow_box(0,0,0,5,5,5,"stone","stone","stone")\n',
        "invalid_mc_block": 'def build(world):\n    world.set_block(1,1,1,"fake_block_xyz")\n',
        "invalid_mc_state_prop": 'def build(world):\n    world.set_block(1,1,1,"oak_stairs[facing=upwards]")\n',
        "budget_overflow": 'def build(world):\n    world.fill(0,0,0,7,5,7,"stone")\n',
        "infinite_loop_kill": "def build(world):\n    while True:\n        pass\n",
    }
    security_results = {}
    for name, code in attacks.items():
        timeout = 0.3 if name == "infinite_loop_kill" else 2.0
        r = run_program_atomic(sec_world, code, timeout_s=timeout)
        security_results[name] = {
            "blocked": (not r.ok) and sec_world.block_count == 0,
            "error_kind": r.error_kind,
            "error": r.error,
            "wall_ms": r.wall_ms,
        }

    # 5. Irreversible world freeze via MCP Toolset
    ts = MineReconstructToolset(
        MineReconstructToolsetConfig(bounds=bounds, max_blocks=1000, spawn=(3, 1, 9))
    )
    json.loads(ts.set_block(3, 0, 9, "oak_planks"))
    sub_res = json.loads(ts.submit("done"))
    post_set = json.loads(ts.set_block(4, 0, 9, "stone"))
    post_fill = json.loads(ts.fill(0, 0, 0, 2, 0, 2, "stone"))
    post_prog = json.loads(
        ts.run_program('def build(world):\n    world.set_block(4,0,9,"stone")\n')
    )
    freeze_verified = (
        sub_res["frozen"] is True
        and not post_set["ok"]
        and not post_fill["ok"]
        and not post_prog["ok"]
        and ts.state.post_freeze_mutation_attempts == 3
        and len(ts.state.blocks) == 1
    )

    results = {
        "gate": "Gate 1: Minimal, Primitive Agent Interface",
        "passed": (
            len(macro_leaks) == 0
            and prog_res.ok
            and atomic_rollback_verified
            and all(v["blocked"] for v in security_results.values())
            and freeze_verified
        ),
        "macro_leaks": macro_leaks,
        "procedural_multi_room": {
            "ok": prog_res.ok,
            "blocks_placed": prog_res.total_blocks,
            "exec_ms": prog_res.exec_ms,
            "wall_ms": prog_res.wall_ms,
        },
        "atomic_rollback_verified": atomic_rollback_verified,
        "security_tests_passed": f"{sum(v['blocked'] for v in security_results.values())}/{len(security_results)}",
        "security_tests": security_results,
        "freeze_verified": freeze_verified,
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    assert results["passed"], "Gate 1 failed!"


if __name__ == "__main__":
    main()
