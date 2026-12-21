"""AST-allowlisted, killable-worker Python sandbox for MineReconstruct.

Modeled on `factory-sim`'s `evolve/sandbox.py` and `evolve/pool.py`, adhering strictly to:
- Minimal, primitive agent interface: ONLY `set_block`, `fill`, `get_block`, and read-only
  metadata (`bounds`, `spawn`, `max_blocks`, `block_count`, `allowed_materials`).
- Zero high-level architectural tools (`hollow_box`, `build_room`, `place_furniture`, etc.).
- Atomic call semantics: any error or timeout rolls back the world completely while
  recording violation counters and returning line-numbered error traces.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
import math
import multiprocessing as mp
import os
import time
import traceback
from typing import Any

from .config import BuildBounds
from .world import (
    VoxelWorld,
    WorldConstraintError,
    WorldFrozenError,
)

MAX_LINES = 300
MAX_CHARS = 20_000


def _discard_print(*values: Any, sep=" ", end="\n", flush=False) -> None:
    """Allow diagnostic prints without exposing streams or formatting user objects."""


SAFE_BUILTIN_NAMES = (
    "abs all any bool dict enumerate filter float int isinstance len list map max min "
    "range reversed round set sorted sum tuple zip"
).split()
SAFE_BUILTINS: dict[str, Any] = {
    name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES
}
SAFE_BUILTINS["print"] = _discard_print

# STRICTLY primitive voxel & decorative-entity facade API — NO architectural macros!
PRIMITIVE_WORLD_API = frozenset(
    "set_block fill get_block place_entity bounds spawn max_blocks block_count "
    "max_entities entity_count entities allowed_materials".split()
)

SAFE_ATTRS = (
    frozenset(
        "min_x max_x min_y max_y min_z max_z width height length volume "
        "append extend insert pop remove index count sort reverse copy clear "
        "get items keys values update setdefault add discard union intersection "
        "difference symmetric_difference "
        "startswith endswith join split strip lstrip rstrip lower upper replace".split()
    )
    | PRIMITIVE_WORLD_API
)

MATH_NAMES = frozenset(n for n in dir(math) if not n.startswith("_"))

FORBIDDEN_NAMES = frozenset(
    "exec eval compile open getattr setattr delattr hasattr globals locals vars dir "
    "type object super input breakpoint help exit quit __import__ format memoryview "
    "bytearray bytes".split()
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
    """Raised when agent code fails static AST security validation."""


class _ASTChecker(ast.NodeVisitor):
    def generic_visit(self, node: ast.AST) -> None:
        if type(node) not in ALLOWED_NODES:
            raise SandboxViolation(
                f"line {getattr(node, 'lineno', '?')}: disallowed syntax {type(node).__name__}"
            )
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_") or node.id in FORBIDDEN_NAMES:
            raise SandboxViolation(
                f"line {node.lineno}: forbidden identifier '{node.id}'"
            )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name.startswith("_"):
            raise SandboxViolation(
                f"line {node.lineno}: private function name '{node.name}' is forbidden"
            )
        if node.decorator_list:
            raise SandboxViolation(
                f"line {node.lineno}: decorators are disallowed in builder programs"
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise SandboxViolation(
                f"line {node.lineno}: private attribute '.{node.attr}' is forbidden"
            )
        if isinstance(node.value, ast.Name) and node.value.id == "math":
            if node.attr not in MATH_NAMES:
                raise SandboxViolation(
                    f"line {node.lineno}: unknown math attribute 'math.{node.attr}'"
                )
        elif node.attr not in SAFE_ATTRS:
            raise SandboxViolation(
                f"line {node.lineno}: disallowed attribute '.{node.attr}'"
            )
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, (bool, int, float, str, type(None))):
            raise SandboxViolation(
                f"line {node.lineno}: disallowed constant type {type(node.value).__name__}"
            )


def static_check_program(source: str) -> ast.Module:
    """Validate untrusted Python source against the strict MineReconstruct AST allowlist."""
    if not isinstance(source, str) or not source.strip():
        raise SandboxViolation("program source cannot be empty")
    if len(source) > MAX_CHARS or len(source.splitlines()) > MAX_LINES:
        raise SandboxViolation(
            f"program exceeds size limits (max {MAX_LINES} lines / {MAX_CHARS} chars)"
        )
    try:
        tree = ast.parse(source, filename="agent_program.py", mode="exec")
    except SyntaxError as exc:
        raise SandboxViolation(
            f"line {exc.lineno or '?'}: SyntaxError: {exc.msg}"
        ) from exc

    _ASTChecker().visit(tree)

    has_build = any(
        isinstance(stmt, ast.FunctionDef) and stmt.name == "build"
        for stmt in tree.body
    )
    if not has_build:
        raise SandboxViolation("program must define a top-level `def build(world):` function")
    return tree


@dataclass(frozen=True)
class BoundsView:
    """Immutable read-only bounds view exposed inside the sandbox."""

    min_x: int
    max_x: int
    min_y: int
    max_y: int
    min_z: int
    max_z: int

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def length(self) -> int:
        return self.max_z - self.min_z + 1

    @property
    def volume(self) -> int:
        return self.width * self.height * self.length


class PrimitiveWorldFacade:
    """Primitives-only facade exposed to sandboxed `def build(world):`.

    Exposes ONLY:
      - `set_block(x, y, z, state)`
      - `fill(x1, y1, z1, x2, y2, z2, state)`
      - `get_block(x, y, z)`
      - read-only properties: `bounds`, `spawn`, `max_blocks`, `block_count`, `allowed_materials`
    """

    __slots__ = ("_world", "_bounds_view")

    def __init__(self, world: VoxelWorld) -> None:
        self._world = world
        b = world.bounds
        self._bounds_view = BoundsView(
            min_x=b.min_x,
            max_x=b.max_x,
            min_y=b.min_y,
            max_y=b.max_y,
            min_z=b.min_z,
            max_z=b.max_z,
        )

    @property
    def bounds(self) -> BoundsView:
        return self._bounds_view

    @property
    def spawn(self) -> tuple[int, int, int]:
        return self._world.spawn

    @property
    def max_blocks(self) -> int:
        return self._world.max_blocks

    @property
    def block_count(self) -> int:
        return self._world.block_count

    @property
    def max_entities(self) -> int:
        return self._world.max_entities

    @property
    def entity_count(self) -> int:
        return self._world.entity_count

    @property
    def entities(self) -> tuple[dict[str, Any], ...]:
        return self._world.entities

    @property
    def allowed_materials(self) -> tuple[str, ...] | None:
        if self._world.allowed_materials is None:
            return None
        return tuple(sorted(self._world.allowed_materials))

    def set_block(self, x: int, y: int, z: int, state: str) -> None:
        self._world.set_block(x, y, z, state)

    def fill(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        state: str,
    ) -> int:
        return self._world.fill(x1, y1, z1, x2, y2, z2, state)

    def get_block(self, x: int, y: int, z: int) -> str:
        return self._world.get_block(x, y, z)

    def place_entity(
        self,
        entity_type: str,
        x: float,
        y: float,
        z: float,
        facing: str = "north",
        properties: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._world.place_entity(
            entity_type, x, y, z, facing=facing, properties=properties
        )


def _format_agent_error(exc: BaseException) -> str:
    """Format line-mapped traceback restricted to `agent_program.py` frames."""
    tb = traceback.extract_tb(exc.__traceback__)
    agent_frames = [f for f in tb if f.filename == "agent_program.py"]
    if agent_frames:
        last = agent_frames[-1]
        return f"line {last.lineno} in {last.name}: {type(exc).__name__}: {exc}"
    return f"{type(exc).__name__}: {exc}"


def _sandbox_worker_main(
    conn: Any,
    source: str,
    bounds_dict: dict[str, int],
    spawn: tuple[int, int, int],
    max_blocks: int,
    max_entities: int,
    allowed_materials: list[str] | None,
    initial_blocks: dict[tuple[int, int, int], str],
    initial_entities: list[dict[str, Any]],
) -> None:
    """Isolated spawned worker entry point."""
    os.environ["PYTHONHASHSEED"] = "0"
    try:
        t0 = time.perf_counter()
        tree = static_check_program(source)
        check_ms = (time.perf_counter() - t0) * 1000.0
        code_obj = compile(tree, "agent_program.py", "exec")

        world = VoxelWorld(
            bounds=BuildBounds(**bounds_dict),
            max_blocks=max_blocks,
            max_entities=max_entities,
            spawn=spawn,
            allowed_materials=allowed_materials,
        )
        if initial_blocks or initial_entities:
            world.replace_blocks_atomic(initial_blocks, new_entities=initial_entities)

        facade = PrimitiveWorldFacade(world)
        ns: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "math": math}

        t1 = time.perf_counter()
        exec(code_obj, ns, ns)
        ns["build"](facade)
        exec_ms = (time.perf_counter() - t1) * 1000.0

        conn.send(
            {
                "ok": True,
                "static_check_ms": round(check_ms, 3),
                "exec_ms": round(exec_ms, 3),
                "blocks": dict(world.blocks),
                "entities": world.to_state_entities(),
                "ops_count": world.ops_count,
            }
        )
    except WorldConstraintError as exc:
        conn.send(
            {
                "ok": False,
                "error_kind": exc.kind,
                "error": _format_agent_error(exc),
            }
        )
    except SandboxViolation as exc:
        conn.send(
            {
                "ok": False,
                "error_kind": "sandbox_violation",
                "error": f"SandboxViolation: {exc}",
            }
        )
    except Exception as exc:  # noqa: BLE001
        conn.send(
            {
                "ok": False,
                "error_kind": "runtime_error",
                "error": _format_agent_error(exc),
            }
        )
    finally:
        conn.close()


@dataclass(frozen=True)
class ProgramRunResult:
    """Result of executing an untrusted agent program against a VoxelWorld."""

    ok: bool
    static_check_ms: float = 0.0
    exec_ms: float = 0.0
    wall_ms: float = 0.0
    ops_count: int = 0
    total_blocks: int = 0
    total_entities: int = 0
    error_kind: str | None = None
    error: str | None = None


def run_program_atomic(
    world: VoxelWorld,
    source: str,
    *,
    reset_first: bool = False,
    timeout_s: float = 2.0,
) -> ProgramRunResult:
    """Execute `source` in a killable `spawn` worker with atomic commit/rollback.

    If `source` fails static AST checks, violates bounds/materials/budget, raises
    a runtime error, or exceeds `timeout_s`, the parent `world` is completely
    unchanged (atomic rollback) and the appropriate violation counter is recorded.
    """
    if world.frozen:
        world.violations["post_freeze_mutation_attempts"] += 1
        raise WorldFrozenError("World is frozen; run_program is rejected after submission.")

    # Fast pre-spawn static AST check (<0.5 ms) so syntax/security errors don't pay spawn cost
    t_wall = time.perf_counter()
    try:
        t_chk = time.perf_counter()
        static_check_program(source)
        pre_check_ms = round((time.perf_counter() - t_chk) * 1000.0, 3)
    except SandboxViolation as exc:
        world.violations["program_error_count"] += 1
        return ProgramRunResult(
            ok=False,
            static_check_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
            total_blocks=world.block_count,
            total_entities=world.entity_count,
            error_kind="sandbox_violation",
            error=f"SandboxViolation: {exc}. Use def build(world), plain Python control flow, and the provided world primitives. Imports and external access are unavailable.",
        )

    initial_blocks = {} if reset_first else dict(world.blocks)
    initial_entities = [] if reset_first else world.to_state_entities()
    allowed_list = (
        sorted(world.allowed_materials) if world.allowed_materials is not None else None
    )

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_sandbox_worker_main,
        args=(
            child_conn,
            source,
            world.bounds.model_dump(),
            world.spawn,
            world.max_blocks,
            world.max_entities,
            allowed_list,
            initial_blocks,
            initial_entities,
        ),
        daemon=True,
    )
    try:
        proc.start()
    except OSError as exc:
        parent_conn.close()
        raise RuntimeError("Could not start construction worker") from exc
    finally:
        child_conn.close()

    try:
        if parent_conn.poll(timeout_s):
            try:
                payload = parent_conn.recv()
            except EOFError as exc:
                raise RuntimeError("Construction worker exited without a result") from exc
            proc.join(timeout=1.0)
        else:
            proc.kill()
            proc.join(timeout=1.0)
            world.violations["program_error_count"] += 1
            return ProgramRunResult(
                ok=False,
                static_check_ms=pre_check_ms,
                wall_ms=round((time.perf_counter() - t_wall) * 1000.0, 3),
                total_blocks=world.block_count,
                total_entities=world.entity_count,
                error_kind="timeout",
                error=f"TimeoutError: program exceeded {timeout_s}s limit and was terminated (world rolled back).",
            )
    finally:
        parent_conn.close()
        if proc.is_alive():
            proc.kill()
        proc.join(timeout=1.0)

    wall_ms = round((time.perf_counter() - t_wall) * 1000.0, 3)

    if not payload.get("ok"):
        kind = payload.get("error_kind", "runtime_error")
        world.violations["program_error_count"] += 1
        if kind in ("out_of_bounds", "invalid_material", "invalid_entity", "budget_exceeded"):
            world.violations["program_constraint_error_count"] += 1
        if kind == "out_of_bounds":
            world.violations["out_of_bounds_attempts"] += 1
        elif kind in ("invalid_material", "invalid_entity"):
            world.violations["invalid_material_attempts"] += 1
        elif kind == "budget_exceeded":
            world.violations["budget_exceeded_attempts"] += 1
        return ProgramRunResult(
            ok=False,
            static_check_ms=pre_check_ms,
            wall_ms=wall_ms,
            total_blocks=world.block_count,
            total_entities=world.entity_count,
            error_kind=kind,
            error=payload.get("error", "Unknown sandbox error"),
        )

    # Atomic commit into trusted parent world
    world.replace_blocks_atomic(
        payload["blocks"],
        ops_delta=int(payload.get("ops_count", 0)),
        new_entities=payload.get("entities"),
    )
    return ProgramRunResult(
        ok=True,
        static_check_ms=float(payload.get("static_check_ms", pre_check_ms)),
        exec_ms=float(payload.get("exec_ms", 0.0)),
        wall_ms=wall_ms,
        ops_count=int(payload.get("ops_count", 0)),
        total_blocks=world.block_count,
        total_entities=world.entity_count,
    )
