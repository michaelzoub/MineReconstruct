"""Trusted bounded VoxelWorld and immutable WorldSnapshot for MineReconstruct.

Design invariants:
- Minimal, primitive operations ONLY: `set_block`, `fill`, `get_block`.
  No high-level architectural macros (no `hollow_box`, `build_room`, `place_furniture`).
- Strict Minecraft 1.20.4 block ID & `[prop=val]` block-state schema enforcement.
- Environment-owned canonical spawn and reference camera pose.
- Irreversible `freeze()` -> immutable `WorldSnapshot` rejecting all post-freeze mutations.
- Pure-Python Sponge `.schem` v2 exporter supporting non-destructive `max_y_clip` cutaways.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from difflib import get_close_matches
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Any, Mapping

from .config import BuildBounds, CameraPose
from .entities import (
    entities_to_rcon_commands,
    validate_entity_spec,
)

_SCHEMA_PATH = Path(__file__).resolve().parent / "_data" / "mc_1_20_4_blocks.json"


class WorldFrozenError(RuntimeError):
    """Raised whenever code attempts to mutate a frozen VoxelWorld."""


class WorldConstraintError(ValueError):
    """Raised when a voxel operation violates bounds, material, state, or budget limits."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@lru_cache(maxsize=1)
def load_mc_1_20_4_schema() -> dict[str, dict[str, Any]]:
    """Load the bundled Minecraft 1.20.4 block ID & block-state schema."""
    if not _SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Bundled MC 1.20.4 block schema missing: {_SCHEMA_PATH}")
    return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))


_MATERIAL_HINTS = {
    "sky": ("light_blue_stained_glass", "light_blue_concrete"),
    "concrete": ("white_concrete", "gray_concrete", "light_gray_concrete"),
    "stained_glass": ("white_stained_glass", "light_gray_stained_glass", "gray_stained_glass"),
    "beige_carpet": ("brown_carpet", "light_gray_carpet", "white_carpet"),
    "stone_wall": ("stone_brick_wall", "cobblestone_wall"),
    "couch": ("oak_stairs", "oak_slab", "white_wool"),
    "sofa": ("oak_stairs", "oak_slab", "white_wool"),
    "chair": ("oak_stairs", "spruce_stairs"),
    "table": ("oak_fence", "oak_pressure_plate", "oak_slab"),
}


def search_materials(query: str, *, allowed_materials=None, schema=None, limit: int = 10) -> list[str]:
    """Rank actual permitted block IDs, including parts for common furniture requests."""
    query = "_".join(query.lower().strip().removeprefix("minecraft:").split())
    if not query or len(query) > 128:
        return []
    ids = (schema if schema is not None else load_mc_1_20_4_schema()).keys()
    if allowed_materials is not None:
        ids = ids & set(allowed_materials)
    reversed_id = "_".join(reversed(query.split("_")))
    aliases = dict.fromkeys((query, reversed_id, *_MATERIAL_HINTS.get(query, ())))
    preferred = [name for name in aliases if name in ids]
    matches = sorted((name for name in ids if query in name and name not in preferred),
                     key=lambda name: (len(name), name))
    if not preferred and not matches:
        matches = get_close_matches(query, sorted(ids), n=limit, cutoff=0.65)
    return (preferred + matches)[:limit]


def parse_block_state(state: str) -> tuple[str, dict[str, str]]:
    """Parse a Minecraft block state string into `(base_name, properties_dict)`.

    Examples:
        "oak_planks" -> ("oak_planks", {})
        "minecraft:oak_stairs[facing=east,half=bottom]"
            -> ("oak_stairs", {"facing": "east", "half": "bottom"})
    """
    if not isinstance(state, str) or not state.strip():
        raise WorldConstraintError("invalid_material", f"Invalid empty block state: {state!r}")
    raw = state.strip()
    if raw.startswith("minecraft:"):
        raw = raw[len("minecraft:") :]
    if "[" in raw:
        if not raw.endswith("]"):
            raise WorldConstraintError("invalid_material", f"Malformed block state syntax: '{state}'")
        name, props_str = raw.split("[", 1)
        name = name.strip()
        props_str = props_str[:-1].strip()
    else:
        name = raw
        props_str = ""

    props: dict[str, str] = {}
    if props_str:
        for item in props_str.split(","):
            item = item.strip()
            if not item:
                continue
            if "=" not in item:
                raise WorldConstraintError(
                    "invalid_material",
                    f"Malformed block state property '{item}' for '{name}'",
                )
            k, v = (part.strip() for part in item.split("=", 1))
            if not k or not v:
                raise WorldConstraintError(
                    "invalid_material",
                    f"Empty block state property key/value in '{state}'",
                )
            props[k] = v
    return name, props


def base_block_name(state: str) -> str:
    """Return the unqualified Minecraft block ID without prefix or state properties."""
    name, _ = parse_block_state(state)
    return name


def validate_block_state(
    state: str,
    *,
    schema: Mapping[str, dict[str, Any]] | None = None,
    allowed_materials: set[str] | frozenset[str] | None = None,
) -> str:
    """Validate and canonicalize a Minecraft 1.20.4 block state string."""
    blk_schema = schema if schema is not None else load_mc_1_20_4_schema()
    name, props = parse_block_state(state)

    if name not in blk_schema:
        if name in {"item_frame", "glow_item_frame", "painting", "armor_stand"}:
            raise WorldConstraintError(
                "invalid_material", f"'{name}' is an entity. Use mc_place_entity with entity_type='{name}'."
            )
        similar = search_materials(name, allowed_materials=allowed_materials, schema=blk_schema, limit=3)
        label = "Build it from" if name in {"couch", "sofa", "chair", "table"} else "Try"
        hint = f" {label}: {', '.join(similar)}." if similar else " Use mc_search_materials."
        raise WorldConstraintError(
            "invalid_material",
            f"Unknown Minecraft 1.20.4 block ID: '{name}'.{hint}",
        )

    if allowed_materials is not None and name != "air" and name not in allowed_materials:
        raise WorldConstraintError(
            "invalid_material",
            f"Material '{name}' is not in the task palette. Examples: {', '.join(sorted(allowed_materials)[:8])}.",
        )

    valid_states = blk_schema[name].get("states", {})
    cleaned: list[str] = []
    for k in sorted(props.keys()):
        v = props[k]
        if k not in valid_states:
            raise WorldConstraintError(
                "invalid_material",
                f"Invalid property '{k}' for '{name}'. Valid properties: {sorted(valid_states.keys())}",
            )
        allowed_vals = valid_states[k]
        if v not in allowed_vals:
            raise WorldConstraintError(
                "invalid_material",
                f"Invalid value '{v}' for '{name}[{k}=...]'. Allowed: {allowed_vals}",
            )
        cleaned.append(f"{k}={v}")

    if cleaned:
        return f"minecraft:{name}[{','.join(cleaned)}]"
    return f"minecraft:{name}"


def export_sponge_schem_v2_bytes(
    blocks: Mapping[tuple[int, int, int], str],
    bounds: BuildBounds,
    *,
    max_y_clip: int | None = None,
) -> bytes:
    """Pure-Python Sponge Schematic v2 (.schem) gzipped NBT serializer."""
    w = bounds.width
    h = (
        bounds.height
        if max_y_clip is None
        else max(1, min(bounds.height, max_y_clip - bounds.min_y + 1))
    )
    length = bounds.length

    palette: dict[str, int] = {"minecraft:air": 0}
    next_id = 1
    data_bytes = bytearray()

    for dy in range(h):
        y = bounds.min_y + dy
        for dz in range(length):
            z = bounds.min_z + dz
            for dx in range(w):
                x = bounds.min_x + dx
                state = blocks.get((x, y, z), "minecraft:air")
                pid = palette.get(state)
                if pid is None:
                    pid = next_id
                    palette[state] = pid
                    next_id += 1
                v = pid
                while True:
                    if (v & ~0x7F) == 0:
                        data_bytes.append(v)
                        break
                    data_bytes.append((v & 0x7F) | 0x80)
                    v >>= 7

    buf = bytearray()

    def w_name(name: str) -> None:
        raw = name.encode("utf-8")
        buf.extend(struct.pack(">H", len(raw)))
        buf.extend(raw)

    def w_tag_int(name: str, val: int) -> None:
        buf.append(3)
        w_name(name)
        buf.extend(struct.pack(">i", val))

    def w_tag_short(name: str, val: int) -> None:
        buf.append(2)
        w_name(name)
        buf.extend(struct.pack(">h", val))

    # Root compound "Schematic"
    buf.append(10)
    w_name("Schematic")
    w_tag_int("Version", 2)
    w_tag_int("DataVersion", 3700)  # Minecraft 1.20.4
    w_tag_short("Width", w)
    w_tag_short("Height", h)
    w_tag_short("Length", length)
    # Offset IntArray [0, 0, 0]
    buf.append(11)
    w_name("Offset")
    buf.extend(struct.pack(">i3i", 3, 0, 0, 0))
    w_tag_int("PaletteMax", next_id)
    # Palette compound
    buf.append(10)
    w_name("Palette")
    for k, v in palette.items():
        w_tag_int(k, v)
    buf.append(0)
    # BlockData byteArray
    buf.append(7)
    w_name("BlockData")
    buf.extend(struct.pack(">i", len(data_bytes)))
    buf.extend(data_bytes)
    # Empty BlockEntities & Entities lists (required by Nucleation / schematic-renderer)
    for lname in ("BlockEntities", "Entities"):
        buf.append(9)
        w_name(lname)
        buf.append(10)
        buf.extend(struct.pack(">i", 0))
    # Metadata compound
    buf.append(10)
    w_name("Metadata")
    w_tag_int("WEOffsetX", 0)
    w_tag_int("WEOffsetY", 0)
    w_tag_int("WEOffsetZ", 0)
    buf.append(0)
    # End root compound
    buf.append(0)

    return gzip.compress(bytes(buf))


@dataclass(frozen=True)
class WorldSnapshot:
    """Immutable frozen snapshot of a completed rollout world for trusted evaluation."""

    blocks: Mapping[tuple[int, int, int], str]
    bounds: BuildBounds
    spawn: tuple[int, int, int]
    canonical_reference_camera: CameraPose
    max_blocks: int
    allowed_materials: tuple[str, ...] | None
    violations: Mapping[str, int]
    submission_notes: str = ""
    submitted_by_agent: bool = False
    entities: tuple[dict[str, Any], ...] = ()

    def get_block(self, x: int, y: int, z: int) -> str:
        return self.blocks.get((int(x), int(y), int(z)), "minecraft:air")

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    @property
    def entity_count(self) -> int:
        return len(self.entities)

    def to_rcon_entity_commands(
        self, *, origin: tuple[int, int, int] = (0, -60, 0)
    ) -> list[str]:
        """Generate Minecraft 1.20.4 RCON `/summon` commands for all placed entities."""
        return entities_to_rcon_commands(self.entities, origin=origin)

    def min_occupied(self, max_y_clip: int | None = None) -> tuple[int, int, int]:
        pts = [
            pos
            for pos in self.blocks.keys()
            if max_y_clip is None or pos[1] <= max_y_clip
        ]
        if not pts:
            return (self.bounds.min_x, self.bounds.min_y, self.bounds.min_z)
        return (
            min(p[0] for p in pts),
            min(p[1] for p in pts),
            min(p[2] for p in pts),
        )

    def export_sponge_schem_v2(
        self,
        out_path: Path | None = None,
        *,
        max_y_clip: int | None = None,
    ) -> bytes:
        gz = export_sponge_schem_v2_bytes(self.blocks, self.bounds, max_y_clip=max_y_clip)
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(gz)
        return gz


class VoxelWorld:
    """Trusted, isolated, bounded voxel world exposing ONLY fundamental primitives.

    Intentionally excludes high-level architectural macros (`hollow_box`, `build_room`,
    `place_furniture`, etc.) so agents construct their own procedural abstractions.
    """

    def __init__(
        self,
        bounds: BuildBounds | None = None,
        *,
        max_blocks: int = 4096,
        max_entities: int = 128,
        spawn: tuple[int, int, int] | None = None,
        canonical_reference_camera: CameraPose | None = None,
        allowed_materials: list[str] | set[str] | tuple[str, ...] | None = None,
        schema: Mapping[str, dict[str, Any]] | None = None,
    ) -> None:
        self.bounds = bounds or BuildBounds()
        self.max_blocks = int(max_blocks)
        self.max_entities = int(max_entities)
        self.spawn: tuple[int, int, int] = spawn or self.bounds.default_spawn()
        self.canonical_reference_camera: CameraPose = (
            canonical_reference_camera or self.bounds.default_reference_camera(self.spawn)
        )
        self.allowed_materials: frozenset[str] | None = (
            frozenset(allowed_materials) if allowed_materials is not None else None
        )
        self._schema = schema if schema is not None else load_mc_1_20_4_schema()
        self._blocks: dict[tuple[int, int, int], str] = {}
        self._entities: list[dict[str, Any]] = []
        self._frozen: bool = False
        self._snapshot: WorldSnapshot | None = None
        self.ops_count: int = 0
        self.violations: dict[str, int] = {
            "out_of_bounds_attempts": 0,
            "invalid_material_attempts": 0,
            "budget_exceeded_attempts": 0,
            "program_error_count": 0,
            "program_constraint_error_count": 0,
            "post_freeze_mutation_attempts": 0,
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def block_count(self) -> int:
        return len(self._blocks)

    @property
    def entity_count(self) -> int:
        return len(self._entities)

    @property
    def blocks(self) -> Mapping[tuple[int, int, int], str]:
        """Read-only view of placed blocks."""
        return MappingProxyType(self._blocks)

    @property
    def entities(self) -> tuple[dict[str, Any], ...]:
        """Read-only snapshot of placed decorative entities."""
        return tuple(dict(e) for e in self._entities)

    def _ensure_mutable(self) -> None:
        if self._frozen:
            self.violations["post_freeze_mutation_attempts"] += 1
            raise WorldFrozenError("World is frozen; mutations are rejected after submission.")

    def _record_constraint_error(self, kind: str, msg: str) -> None:
        key_map = {
            "out_of_bounds": "out_of_bounds_attempts",
            "invalid_material": "invalid_material_attempts",
            "invalid_entity": "invalid_material_attempts",
            "budget_exceeded": "budget_exceeded_attempts",
        }
        if kind in key_map:
            self.violations[key_map[kind]] += 1
        raise WorldConstraintError(kind, msg)

    def set_block(self, x: int, y: int, z: int, block_state: str) -> None:
        """Place or clear (`air`) a single voxel inside build bounds."""
        self._ensure_mutable()
        ix, iy, iz = int(x), int(y), int(z)
        if not self.bounds.contains(ix, iy, iz):
            self._record_constraint_error(
                "out_of_bounds",
                f"Coordinate ({ix},{iy},{iz}) is outside bounds "
                f"[{self.bounds.min_x}..{self.bounds.max_x}, "
                f"{self.bounds.min_y}..{self.bounds.max_y}, "
                f"{self.bounds.min_z}..{self.bounds.max_z}].",
            )
        try:
            canon = validate_block_state(
                block_state,
                schema=self._schema,
                allowed_materials=self.allowed_materials,
            )
        except WorldConstraintError as exc:
            self.violations["invalid_material_attempts"] += 1
            raise exc

        self.ops_count += 1
        key = (ix, iy, iz)
        if base_block_name(canon) == "air":
            self._blocks.pop(key, None)
            return

        if key not in self._blocks and len(self._blocks) >= self.max_blocks:
            self._record_constraint_error(
                "budget_exceeded",
                f"Block budget exceeded ({self.max_blocks}).",
            )
        self._blocks[key] = canon

    def fill(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        block_state: str,
    ) -> int:
        """Fill an axis-aligned rectangular volume with a single block state."""
        self._ensure_mutable()
        lo_x, hi_x = min(int(x1), int(x2)), max(int(x1), int(x2))
        lo_y, hi_y = min(int(y1), int(y2)), max(int(y1), int(y2))
        lo_z, hi_z = min(int(z1), int(z2)), max(int(z1), int(z2))
        if not (
            self.bounds.contains(lo_x, lo_y, lo_z)
            and self.bounds.contains(hi_x, hi_y, hi_z)
        ):
            self._record_constraint_error(
                "out_of_bounds",
                f"Fill region ({lo_x},{lo_y},{lo_z})..({hi_x},{hi_y},{hi_z}) exceeds build bounds "
                f"[x={self.bounds.min_x}..{self.bounds.max_x}, "
                f"y={self.bounds.min_y}..{self.bounds.max_y}, z={self.bounds.min_z}..{self.bounds.max_z}].",
            )
        try:
            canon = validate_block_state(
                block_state,
                schema=self._schema,
                allowed_materials=self.allowed_materials,
            )
        except WorldConstraintError as exc:
            self.violations["invalid_material_attempts"] += 1
            raise exc

        is_air = base_block_name(canon) == "air"
        if not is_air:
            added = 0
            for x in range(lo_x, hi_x + 1):
                for y in range(lo_y, hi_y + 1):
                    for z in range(lo_z, hi_z + 1):
                        if (x, y, z) not in self._blocks:
                            added += 1
            if len(self._blocks) + added > self.max_blocks:
                self._record_constraint_error(
                    "budget_exceeded",
                    f"Fill would require {len(self._blocks) + added} blocks (budget {self.max_blocks}).",
                )

        self.ops_count += 1
        modified = 0
        for x in range(lo_x, hi_x + 1):
            for y in range(lo_y, hi_y + 1):
                for z in range(lo_z, hi_z + 1):
                    if is_air:
                        self._blocks.pop((x, y, z), None)
                    else:
                        self._blocks[(x, y, z)] = canon
                    modified += 1
        return modified

    def get_block(self, x: int, y: int, z: int) -> str:
        """Return the canonical block state at `(x, y, z)` or `minecraft:air`."""
        return self._blocks.get((int(x), int(y), int(z)), "minecraft:air")

    def place_entity(
        self,
        entity_type: str,
        x: float,
        y: float,
        z: float,
        facing: str = "north",
        properties: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Place a validated static decorative Minecraft 1.20.4 entity inside build bounds."""
        self._ensure_mutable()
        if len(self._entities) >= self.max_entities:
            self._record_constraint_error(
                "budget_exceeded",
                f"Entity budget exceeded ({self.max_entities}).",
            )
        try:
            canon = validate_entity_spec(
                entity_type,
                x,
                y,
                z,
                bounds=self.bounds,
                facing=facing,
                properties=properties,
                schema=self._schema,
            )
        except WorldConstraintError as exc:
            self._record_constraint_error(exc.kind, str(exc))
            raise  # unreachable
        self.ops_count += 1
        self._entities.append(canon)
        return dict(canon)

    def clear(self) -> None:
        """Clear all placed blocks and entities (rejected if frozen)."""
        self._ensure_mutable()
        self._blocks.clear()
        self._entities.clear()

    def replace_blocks_atomic(
        self,
        new_blocks: dict[tuple[int, int, int], str],
        ops_delta: int = 0,
        new_entities: list[dict[str, Any]] | None = None,
    ) -> None:
        """Atomically commit validated blocks (and optional entities) produced by a sandboxed worker."""
        self._ensure_mutable()
        if len(new_blocks) > self.max_blocks:
            self._record_constraint_error(
                "budget_exceeded",
                f"Program result exceeds block budget ({len(new_blocks)} > {self.max_blocks}).",
            )
        for (x, y, z), st in new_blocks.items():
            if not self.bounds.contains(x, y, z):
                self._record_constraint_error(
                    "out_of_bounds",
                    f"Program emitted out-of-bounds block at ({x},{y},{z}).",
                )
            validate_block_state(st, schema=self._schema, allowed_materials=self.allowed_materials)

        validated_entities: list[dict[str, Any]] | None = None
        if new_entities is not None:
            if len(new_entities) > self.max_entities:
                self._record_constraint_error(
                    "budget_exceeded",
                    f"Program result exceeds entity budget ({len(new_entities)} > {self.max_entities}).",
                )
            validated_entities = [
                validate_entity_spec(
                    e["entity_type"],
                    e["x"],
                    e["y"],
                    e["z"],
                    bounds=self.bounds,
                    facing=e.get("facing", "north"),
                    properties=e.get("properties"),
                    schema=self._schema,
                )
                for e in new_entities
            ]

        self._blocks = dict(new_blocks)
        if validated_entities is not None:
            self._entities = validated_entities
        self.ops_count += ops_delta

    def spawn_status(self) -> dict[str, Any]:
        """Check the canonical spawn with the same collision rules used by the verifier."""
        from .verifier import standing_surface_height

        surface = standing_surface_height(self.snapshot(), *self.spawn, schema=self._schema)
        return {"spawn": list(self.spawn), "spawn_valid": surface is not None, "spawn_surface_y": surface}

    def summary(self, *, slice_y: int | None = None) -> dict[str, Any]:
        """Return a lightweight agent-safe summary of the current world."""
        counts: dict[str, int] = {}
        for st in self._blocks.values():
            bn = base_block_name(st)
            counts[bn] = counts.get(bn, 0) + 1
        top_materials = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:32])

        out: dict[str, Any] = {
            "bounds": self.bounds.model_dump(),
            **self.spawn_status(),
            "block_count": len(self._blocks),
            "max_blocks": self.max_blocks,
            "budget_remaining": self.max_blocks - len(self._blocks),
            "entity_count": len(self._entities),
            "max_entities": self.max_entities,
            "unique_block_states": len(set(self._blocks.values())),
            "materials": top_materials,
            "frozen": self._frozen,
        }
        if slice_y is not None:
            iy = int(slice_y)
            if self.bounds.min_y <= iy <= self.bounds.max_y:
                slice_cells = [
                    {"x": x, "z": z, "state": st}
                    for (x, y, z), st in sorted(self._blocks.items())
                    if y == iy
                ]
                # Bound response size so context cannot explode
                out["slice_y"] = iy
                out["slice_block_count"] = len(slice_cells)
                out["slice_blocks"] = slice_cells[:256]
                out["slice_truncated"] = len(slice_cells) > 256
            else:
                out["slice_error"] = f"slice_y={iy} outside [{self.bounds.min_y}, {self.bounds.max_y}]"
        return out

    def freeze(self, *, notes: str = "", submitted_by_agent: bool = True) -> WorldSnapshot:
        """Irreversibly freeze the world state and return an immutable `WorldSnapshot`."""
        if self._frozen and self._snapshot is not None:
            return self._snapshot
        self._frozen = True
        self._snapshot = self.snapshot(notes=notes, submitted_by_agent=submitted_by_agent)
        return self._snapshot

    def snapshot(self, *, notes: str = "", submitted_by_agent: bool = False) -> WorldSnapshot:
        """Copy the current world for inspection without changing its lifecycle."""
        return WorldSnapshot(
            blocks=MappingProxyType(dict(self._blocks)),
            bounds=self.bounds.model_copy(deep=True),
            spawn=self.spawn,
            canonical_reference_camera=self.canonical_reference_camera.model_copy(deep=True),
            max_blocks=self.max_blocks,
            allowed_materials=tuple(sorted(self.allowed_materials)) if self.allowed_materials is not None else None,
            violations=MappingProxyType(dict(self.violations)),
            submission_notes=notes,
            submitted_by_agent=submitted_by_agent,
            entities=tuple(dict(e) for e in self._entities),
        )

    def to_state_blocks(self) -> dict[str, str]:
        """Serialize blocks to string-keyed dict for `MineReconstructState`."""
        return {f"{x},{y},{z}": st for (x, y, z), st in self._blocks.items()}

    def to_state_entities(self) -> list[dict[str, Any]]:
        """Serialize entities to list of dicts for `MineReconstructState`."""
        return [dict(e) for e in self._entities]

    @classmethod
    def from_state_blocks(
        cls,
        state_blocks: Mapping[str, str],
        *,
        bounds: BuildBounds,
        max_blocks: int,
        max_entities: int = 128,
        state_entities: list[dict[str, Any]] | None = None,
        spawn: tuple[int, int, int] | None = None,
        canonical_reference_camera: CameraPose | None = None,
        allowed_materials: list[str] | set[str] | tuple[str, ...] | None = None,
        frozen: bool = False,
        violations: Mapping[str, int] | None = None,
    ) -> VoxelWorld:
        """Reconstruct a VoxelWorld from serialized `MineReconstructState`."""
        world = cls(
            bounds=bounds,
            max_blocks=max_blocks,
            max_entities=max_entities,
            spawn=spawn,
            canonical_reference_camera=canonical_reference_camera,
            allowed_materials=allowed_materials,
        )
        for k, st in state_blocks.items():
            x_s, y_s, z_s = k.split(",")
            world._blocks[(int(x_s), int(y_s), int(z_s))] = st
        if state_entities:
            world._entities = [dict(e) for e in state_entities]
        if violations:
            for vk, vv in violations.items():
                if vk in world.violations:
                    world.violations[vk] = int(vv)
        if frozen:
            world.freeze(submitted_by_agent=True)
        return world
