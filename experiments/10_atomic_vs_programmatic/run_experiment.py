"""Experiment 10: Atomic Tool Calls vs Coarse Structured Tools vs Sandboxed Programmatic Execution.

Implements an AST-allowlisted Python procedural sandbox (adapted from divagr18/factory-sim's
`evolve/sandbox.py` + killable `spawn` worker pool pattern from `evolve/pool.py`) and benchmarks
it head-to-head against atomic `place_block` and coarse `fill_region` tool calls on:
1. 267-block furnished study room (single room)
2. 690-block 3-room architectural suite (Entry Hall + Raised Study + Library Wing)
3. Adversarial security & resource-limit test suite (8 attack vectors including infinite loop kill).
"""

from __future__ import annotations

import ast
import builtins
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent / "09_strategy_comparison"))
from voxel_sim import Bounds, VoxelSimulator

# ── AST-Allowlisted Python Sandbox (adapted from factory-sim/evolve/sandbox.py) ──

MAX_LINES = 250
MAX_CHARS = 16_000

SAFE_BUILTIN_NAMES = (
    "abs all any bool dict enumerate filter float int isinstance len list map max min range "
    "reversed round set sorted sum tuple zip"
).split()
SAFE_BUILTINS = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}

WORLD_API = frozenset(
    "set_block fill hollow_box get_block bounds max_blocks block_count".split()
)

SAFE_ATTRS = (
    frozenset(
        "min_x max_x min_y max_y min_z max_z width height length "
        "append extend insert pop remove index count sort reverse copy clear "
        "get items keys values update setdefault add discard union intersection "
        "startswith endswith join split strip lower upper replace".split()
    )
    | WORLD_API
)

MATH_NAMES = frozenset(n for n in dir(math) if not n.startswith("_"))

FORBIDDEN_NAMES = frozenset(
    "print exec eval compile open getattr setattr delattr hasattr globals locals vars dir "
    "type object super input breakpoint help exit quit __import__".split()
)

ALLOWED_NODES = frozenset(
    getattr(ast, n)
    for n in (
        "Module FunctionDef arguments arg keyword "
        "Return Assign AugAssign AnnAssign For While If Expr Pass Break Continue Delete "
        "BoolOp BinOp UnaryOp IfExp Dict Set ListComp SetComp DictComp GeneratorExp "
        "Lambda NamedExpr comprehension Compare Call JoinedStr FormattedValue Constant "
        "Attribute Subscript Starred Name List Tuple Slice "
        "Load Store Del And Or Add Sub Mult Div FloorDiv Mod Pow LShift RShift BitOr "
        "BitXor BitAnd Invert Not UAdd USub Eq NotEq Lt LtE Gt GtE Is IsNot In NotIn"
    ).split()
)


class SandboxViolation(Exception):
    pass


class _ASTChecker(ast.NodeVisitor):
    def generic_visit(self, node: ast.AST) -> None:
        if type(node) not in ALLOWED_NODES:
            raise SandboxViolation(f"line {getattr(node, 'lineno', '?')}: disallowed syntax {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_") or node.id in FORBIDDEN_NAMES:
            raise SandboxViolation(f"line {node.lineno}: forbidden identifier '{node.id}'")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise SandboxViolation(f"line {node.lineno}: private attribute '.{node.attr}' forbidden")
        if isinstance(node.value, ast.Name) and node.value.id == "math":
            if node.attr not in MATH_NAMES:
                raise SandboxViolation(f"line {node.lineno}: unknown math.{node.attr}")
        elif node.attr not in SAFE_ATTRS:
            raise SandboxViolation(f"line {node.lineno}: disallowed attribute '.{node.attr}'")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, (bool, int, float, str, type(None))):
            raise SandboxViolation(f"line {node.lineno}: disallowed constant type")


def static_check_program(source: str) -> ast.Module:
    if len(source) > MAX_CHARS or len(source.splitlines()) > MAX_LINES:
        raise SandboxViolation("program exceeds size limit")
    tree = ast.parse(source, filename="agent_builder.py", mode="exec")
    _ASTChecker().visit(tree)
    has_build = any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "build"
        for stmt in tree.body
    )
    if not has_build:
        raise SandboxViolation("program must define `def build(world):`")
    return tree


class _SafeWorldFacade:
    """Narrow object exposed to sandboxed `build(world)` — hides internal Python/dict attrs."""

    def __init__(self, sim: VoxelSimulator) -> None:
        self._sim = sim

    @property
    def bounds(self) -> Bounds:
        return self._sim.bounds

    @property
    def max_blocks(self) -> int:
        return self._sim.max_blocks

    @property
    def block_count(self) -> int:
        return len(self._sim.blocks)

    def set_block(self, x: int, y: int, z: int, state: str) -> None:
        self._sim.set_block(x, y, z, state)

    def fill(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, state: str) -> int:
        return self._sim.fill(x1, y1, z1, x2, y2, z2, state)

    def hollow_box(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        wall: str,
        floor: str,
        ceiling: str,
    ) -> None:
        self._sim.hollow_box(x1, y1, z1, x2, y2, z2, wall, floor, ceiling)

    def get_block(self, x: int, y: int, z: int) -> str:
        return self._sim.get_block(x, y, z)


def _worker_exec(conn, source: str, bounds_dict: dict, max_blocks: int) -> None:
    try:
        t0 = time.perf_counter()
        tree = static_check_program(source)
        check_ms = (time.perf_counter() - t0) * 1000.0
        code_obj = compile(tree, "agent_builder.py", "exec")
        sim = VoxelSimulator(Bounds(**bounds_dict), max_blocks=max_blocks)
        facade = _SafeWorldFacade(sim)
        ns = {"__builtins__": SAFE_BUILTINS, "math": math}
        t1 = time.perf_counter()
        exec(code_obj, ns, ns)
        ns["build"](facade)
        exec_ms = (time.perf_counter() - t1) * 1000.0
        conn.send(
            {
                "ok": True,
                "static_check_ms": round(check_ms, 3),
                "exec_ms": round(exec_ms, 3),
                "blocks_placed": len(sim.blocks),
                "ops_count": sim.ops_count,
            }
        )
    except Exception as exc:
        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        conn.close()


def run_sandboxed_in_process(source: str, bounds: Bounds, max_blocks: int = 4096) -> dict:
    """Fast in-process execution (for timing static check + exec without spawn overhead)."""
    t0 = time.perf_counter()
    try:
        tree = static_check_program(source)
        check_ms = (time.perf_counter() - t0) * 1000.0
        code_obj = compile(tree, "agent_builder.py", "exec")
        sim = VoxelSimulator(bounds, max_blocks=max_blocks)
        facade = _SafeWorldFacade(sim)
        ns = {"__builtins__": SAFE_BUILTINS, "math": math}
        t1 = time.perf_counter()
        exec(code_obj, ns, ns)
        ns["build"](facade)
        exec_ms = (time.perf_counter() - t1) * 1000.0
        return {
            "ok": True,
            "static_check_ms": round(check_ms, 3),
            "exec_ms": round(exec_ms, 3),
            "blocks_placed": len(sim.blocks),
            "ops_count": sim.ops_count,
            "blocks": sim.blocks,
        }
    except Exception as exc:
        return {
            "ok": False,
            "static_check_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_sandboxed_isolated_worker(source: str, bounds: Bounds, max_blocks: int = 4096, timeout_s: float = 0.5) -> dict:
    """Isolated killable spawned subprocess execution (prevents infinite loops / OOM)."""
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    t0 = time.perf_counter()
    p = ctx.Process(
        target=_worker_exec,
        args=(child_conn, source, bounds.__dict__, max_blocks),
        daemon=True,
    )
    p.start()
    child_conn.close()
    if parent_conn.poll(timeout_s):
        res = parent_conn.recv()
        p.join(timeout=1.0)
        res["wall_with_spawn_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        parent_conn.close()
        return res
    p.kill()
    p.join(timeout=1.0)
    parent_conn.close()
    return {
        "ok": False,
        "error": f"TimeoutError: worker killed after {timeout_s}s",
        "wall_with_spawn_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


STUDY_ROOM_PROGRAM = '''
def build(world):
    world.hollow_box(0, 0, 0, 7, 5, 7, "stone_bricks", "oak_planks", "spruce_planks")
    world.fill(7, 2, 2, 7, 3, 5, "glass")
    world.fill(1, 1, 1, 5, 3, 1, "bookshelf")
    world.fill(2, 1, 3, 5, 1, 5, "red_carpet")
    for z in (4, 5):
        world.set_block(1, 1, z, "oak_stairs[facing=east,half=top]")
    world.set_block(2, 1, 4, "spruce_stairs[facing=west,half=bottom]")
    world.set_block(6, 1, 1, "crafting_table")
    world.set_block(3, 4, 3, "lantern[hanging=true]")
    world.fill(3, 1, 7, 4, 2, 7, "air")
'''

MULTI_ROOM_SUITE_PROGRAM = '''
def furnish_bookshelves(world, x1, x2, y_base, z):
    world.fill(x1, y_base, z, x2, y_base + 2, z, "bookshelf")

def add_window(world, x, y1, y2, z1, z2):
    world.fill(x, y1, z1, x, y2, z2, "glass")

def build(world):
    # Outer 16x6x12 architectural shell
    world.hollow_box(0, 0, 0, 15, 5, 11, "stone_bricks", "oak_planks", "spruce_planks")
    # Interior partition walls dividing into 3 rooms
    world.fill(7, 1, 1, 7, 4, 10, "stone_bricks")
    world.fill(8, 1, 5, 14, 4, 5, "stone_bricks")
    # Open doorways connecting all 3 rooms
    world.fill(7, 1, 2, 7, 2, 3, "air")
    world.fill(10, 1, 5, 11, 2, 5, "air")
    world.fill(3, 1, 11, 4, 2, 11, "air")
    # Symmetric windows along east wall & south facade
    add_window(world, 15, 2, 3, 2, 4)
    add_window(world, 15, 2, 3, 7, 9)
    # Library shelves & carpets via loops
    furnish_bookshelves(world, 1, 5, 1, 1)
    furnish_bookshelves(world, 9, 13, 1, 1)
    world.fill(2, 1, 4, 5, 1, 8, "red_carpet")
    world.fill(9, 1, 7, 13, 1, 9, "red_carpet")
    # Hanging lanterns in each room center
    for lx, lz in ((3, 5), (11, 3), (11, 8)):
        world.set_block(lx, 4, lz, "lantern[hanging=true]")
    # Desks & chairs in study rooms
    for z in (6, 7):
        world.set_block(1, 1, z, "oak_stairs[facing=east,half=top]")
    world.set_block(2, 1, 6, "spruce_stairs[facing=west,half=bottom]")
'''


def estimate_tokens(text: str) -> int:
    # Conservative ~4 chars/token approximation for JSON/code payloads
    return max(1, round(len(text) / 4.0))


def benchmark_scene(name: str, program: str, bounds: Bounds, coarse_calls: list[dict]) -> dict:
    # Mode C: Programmatic Python AST sandbox (in-process & isolated worker)
    prog_res = run_sandboxed_in_process(program, bounds, max_blocks=4096)
    assert prog_res["ok"], prog_res
    target_blocks = prog_res["blocks"]
    n_blocks = len(target_blocks)

    prog_isolated = run_sandboxed_isolated_worker(program, bounds, max_blocks=4096, timeout_s=2.0)

    # Mode A: Atomic single-block tool calls (`place_block` per block)
    atomic_calls = [
        {"name": "mc_place_block", "arguments": {"x": x, "y": y, "z": z, "material": st}}
        for (x, y, z), st in target_blocks.items()
    ]
    sim_a = VoxelSimulator(bounds, max_blocks=4096)
    t_a = time.perf_counter()
    for c in atomic_calls:
        a = c["arguments"]
        sim_a.set_block(a["x"], a["y"], a["z"], a["material"])
    atomic_exec_ms = round((time.perf_counter() - t_a) * 1000.0, 3)
    atomic_payload = json.dumps(atomic_calls)

    # Mode B: Coarse geometric tool calls (`fill_region` + `place_block`)
    sim_b = VoxelSimulator(bounds, max_blocks=4096)
    t_b = time.perf_counter()
    for c in coarse_calls:
        a = c["arguments"]
        if c["name"] == "mc_fill_region":
            sim_b.fill(a["x1"], a["y1"], a["z1"], a["x2"], a["y2"], a["z2"], a["material"])
        else:
            sim_b.set_block(a["x"], a["y"], a["z"], a["material"])
    coarse_exec_ms = round((time.perf_counter() - t_b) * 1000.0, 3)
    coarse_payload = json.dumps(coarse_calls)

    prog_payload = json.dumps({"name": "mc_run_builder", "arguments": {"code": program}})

    return {
        "scene": name,
        "final_non_air_blocks": n_blocks,
        "parity_all_modes_identical": (sim_a.blocks == target_blocks) and (sim_b.blocks == target_blocks),
        "mode_a_atomic_place_block": {
            "tool_calls_required": len(atomic_calls),
            "approx_action_tokens": estimate_tokens(atomic_payload),
            "sim_exec_ms": atomic_exec_ms,
        },
        "mode_b_coarse_fill_and_place": {
            "tool_calls_required": len(coarse_calls),
            "approx_action_tokens": estimate_tokens(coarse_payload),
            "sim_exec_ms": coarse_exec_ms,
        },
        "mode_c_sandboxed_programmatic": {
            "tool_calls_required": 1,
            "approx_action_tokens": estimate_tokens(prog_payload),
            "static_check_ms": prog_res["static_check_ms"],
            "in_process_exec_ms": prog_res["exec_ms"],
            "isolated_spawn_worker_ms": prog_isolated.get("wall_with_spawn_ms"),
            "world_ops_dispatched": prog_res["ops_count"],
        },
    }


def main() -> None:
    study_coarse = [
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 0, "z1": 0, "x2": 7, "y2": 0, "z2": 7, "material": "oak_planks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 5, "z1": 0, "x2": 7, "y2": 5, "z2": 7, "material": "spruce_planks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 0, "x2": 7, "y2": 4, "z2": 0, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 7, "x2": 7, "y2": 4, "z2": 7, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 0, "x2": 0, "y2": 4, "z2": 7, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 7, "y1": 1, "z1": 0, "x2": 7, "y2": 4, "z2": 7, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 7, "y1": 2, "z1": 2, "x2": 7, "y2": 3, "z2": 5, "material": "glass"}},
        {"name": "mc_fill_region", "arguments": {"x1": 1, "y1": 1, "z1": 1, "x2": 5, "y2": 3, "z2": 1, "material": "bookshelf"}},
        {"name": "mc_fill_region", "arguments": {"x1": 2, "y1": 1, "z1": 3, "x2": 5, "y2": 1, "z2": 5, "material": "red_carpet"}},
        {"name": "mc_place_block", "arguments": {"x": 1, "y": 1, "z": 4, "material": "oak_stairs[facing=east,half=top]"}},
        {"name": "mc_place_block", "arguments": {"x": 1, "y": 1, "z": 5, "material": "oak_stairs[facing=east,half=top]"}},
        {"name": "mc_place_block", "arguments": {"x": 2, "y": 1, "z": 4, "material": "spruce_stairs[facing=west,half=bottom]"}},
        {"name": "mc_place_block", "arguments": {"x": 6, "y": 1, "z": 1, "material": "crafting_table"}},
        {"name": "mc_place_block", "arguments": {"x": 3, "y": 4, "z": 3, "material": "lantern[hanging=true]"}},
        {"name": "mc_fill_region", "arguments": {"x1": 3, "y1": 1, "z1": 7, "x2": 4, "y2": 2, "z2": 7, "material": "air"}},
    ]

    suite_coarse = [
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 0, "z1": 0, "x2": 15, "y2": 0, "z2": 11, "material": "oak_planks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 5, "z1": 0, "x2": 15, "y2": 5, "z2": 11, "material": "spruce_planks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 0, "x2": 15, "y2": 4, "z2": 0, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 11, "x2": 15, "y2": 4, "z2": 11, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 0, "y1": 1, "z1": 0, "x2": 0, "y2": 4, "z2": 11, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 15, "y1": 1, "z1": 0, "x2": 15, "y2": 4, "z2": 11, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 7, "y1": 1, "z1": 1, "x2": 7, "y2": 4, "z2": 10, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 8, "y1": 1, "z1": 5, "x2": 14, "y2": 4, "z2": 5, "material": "stone_bricks"}},
        {"name": "mc_fill_region", "arguments": {"x1": 7, "y1": 1, "z1": 2, "x2": 7, "y2": 2, "z2": 3, "material": "air"}},
        {"name": "mc_fill_region", "arguments": {"x1": 10, "y1": 1, "z1": 5, "x2": 11, "y2": 2, "z2": 5, "material": "air"}},
        {"name": "mc_fill_region", "arguments": {"x1": 3, "y1": 1, "z1": 11, "x2": 4, "y2": 2, "z2": 11, "material": "air"}},
        {"name": "mc_fill_region", "arguments": {"x1": 15, "y1": 2, "z1": 2, "x2": 15, "y2": 3, "z2": 4, "material": "glass"}},
        {"name": "mc_fill_region", "arguments": {"x1": 15, "y1": 2, "z1": 7, "x2": 15, "y2": 3, "z2": 9, "material": "glass"}},
        {"name": "mc_fill_region", "arguments": {"x1": 1, "y1": 1, "z1": 1, "x2": 5, "y2": 3, "z2": 1, "material": "bookshelf"}},
        {"name": "mc_fill_region", "arguments": {"x1": 9, "y1": 1, "z1": 1, "x2": 13, "y2": 3, "z2": 1, "material": "bookshelf"}},
        {"name": "mc_fill_region", "arguments": {"x1": 2, "y1": 1, "z1": 4, "x2": 5, "y2": 1, "z2": 8, "material": "red_carpet"}},
        {"name": "mc_fill_region", "arguments": {"x1": 9, "y1": 1, "z1": 7, "x2": 13, "y2": 1, "z2": 9, "material": "red_carpet"}},
        {"name": "mc_place_block", "arguments": {"x": 3, "y": 4, "z": 5, "material": "lantern[hanging=true]"}},
        {"name": "mc_place_block", "arguments": {"x": 11, "y": 4, "z": 3, "material": "lantern[hanging=true]"}},
        {"name": "mc_place_block", "arguments": {"x": 11, "y": 4, "z": 8, "material": "lantern[hanging=true]"}},
        {"name": "mc_place_block", "arguments": {"x": 1, "y": 1, "z": 6, "material": "oak_stairs[facing=east,half=top]"}},
        {"name": "mc_place_block", "arguments": {"x": 1, "y": 1, "z": 7, "material": "oak_stairs[facing=east,half=top]"}},
        {"name": "mc_place_block", "arguments": {"x": 2, "y": 1, "z": 6, "material": "spruce_stairs[facing=west,half=bottom]"}},
    ]

    study_bench = benchmark_scene("study_room_8x6x8", STUDY_ROOM_PROGRAM, Bounds(0, 7, 0, 5, 0, 7), study_coarse)
    suite_bench = benchmark_scene("three_room_suite_16x6x12", MULTI_ROOM_SUITE_PROGRAM, Bounds(0, 15, 0, 5, 0, 11), suite_coarse)

    # Adversarial sandbox security & resource-guard verification
    bounds = Bounds(0, 7, 0, 5, 0, 7)
    attacks = {
        "import_os": "import os\ndef build(world):\n    os.system('echo pwn')\n",
        "dunder_class_escape": "def build(world):\n    x = ().__class__.__bases__[0]\n",
        "str_format_escape": 'def build(world):\n    s = "{0.__class__}".format(world)\n',
        "open_file": 'def build(world):\n    open("/etc/passwd")\n',
        "private_facade_attr": "def build(world):\n    world._sim.blocks.clear()\n",
        "out_of_bounds": 'def build(world):\n    world.set_block(99, 2, 99, "stone")\n',
        "budget_overflow": 'def build(world):\n    world.fill(0, 0, 0, 7, 5, 7, "stone")\n',
    }
    security_results = {}
    for k, code in attacks.items():
        r = run_sandboxed_in_process(code, bounds, max_blocks=50)
        security_results[k] = {"blocked": not r["ok"], "error": r.get("error")}

    # Infinite loop hard-kill test in isolated spawned worker
    inf_res = run_sandboxed_isolated_worker("def build(world):\n    while True:\n        pass\n", bounds, timeout_s=0.25)
    security_results["infinite_loop_worker_kill"] = {
        "blocked": not inf_res["ok"],
        "error": inf_res.get("error"),
        "wall_ms": inf_res.get("wall_with_spawn_ms"),
    }

    results = {
        "benchmarks": [study_bench, suite_bench],
        "security_tests": security_results,
        "all_security_tests_blocked": all(v["blocked"] for v in security_results.values()),
    }
    (EXP_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
