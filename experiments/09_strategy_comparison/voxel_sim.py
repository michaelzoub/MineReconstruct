"""Lightweight in-memory Voxel-State Simulator with Sponge .schem v2 export and BFS navigability.

Designed as Strategy 2 for Experiment 9 (comparison against live Minecraft 1.20.4 + Mineflayer).
"""

from __future__ import annotations

import gzip
import struct
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PASSABLE_BLOCKS = frozenset(
    {
        "air",
        "cave_air",
        "void_air",
        "red_carpet",
        "blue_carpet",
        "white_carpet",
        "gray_carpet",
        "brown_carpet",
        "torch",
        "wall_torch",
        "lantern",
        "soul_lantern",
    }
)


def base_block_name(state: str) -> str:
    """Strip minecraft: prefix and [prop=val,...] state suffix."""
    s = state.strip()
    if s.startswith("minecraft:"):
        s = s[len("minecraft:") :]
    if "[" in s:
        s = s.split("[", 1)[0]
    return s


def canonical_state(state: str) -> str:
    s = state.strip()
    return s if s.startswith("minecraft:") else f"minecraft:{s}"


@dataclass(frozen=True)
class Bounds:
    min_x: int = 0
    max_x: int = 15
    min_y: int = 0
    max_y: int = 11
    min_z: int = 0
    max_z: int = 15

    def contains(self, x: int, y: int, z: int) -> bool:
        return (
            self.min_x <= x <= self.max_x
            and self.min_y <= y <= self.max_y
            and self.min_z <= z <= self.max_z
        )

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def length(self) -> int:
        return self.max_z - self.min_z + 1


class VoxelSimulator:
    """Bounded, deterministic Minecraft-compatible voxel-state simulator."""

    def __init__(
        self,
        bounds: Bounds | None = None,
        max_blocks: int = 4096,
        allowed_materials: set[str] | None = None,
    ) -> None:
        self.bounds = bounds or Bounds()
        self.max_blocks = max_blocks
        self.allowed_materials = allowed_materials
        self.blocks: dict[tuple[int, int, int], str] = {}
        self.ops_count = 0
        self.violations: list[str] = []

    def reset(self) -> None:
        self.blocks.clear()
        self.ops_count = 0
        self.violations.clear()

    def _check_material(self, state: str) -> str:
        name = base_block_name(state)
        if self.allowed_materials is not None and name != "air" and name not in self.allowed_materials:
            msg = f"Disallowed material: {name}"
            self.violations.append(msg)
            raise ValueError(msg)
        return canonical_state(state)

    def set_block(self, x: int, y: int, z: int, state: str) -> None:
        x, y, z = int(x), int(y), int(z)
        if not self.bounds.contains(x, y, z):
            msg = f"Out of bounds: ({x},{y},{z})"
            self.violations.append(msg)
            raise ValueError(msg)
        canon = self._check_material(state)
        self.ops_count += 1
        key = (x, y, z)
        if base_block_name(canon) == "air":
            self.blocks.pop(key, None)
            return
        if key not in self.blocks and len(self.blocks) >= self.max_blocks:
            msg = f"Block budget exceeded ({self.max_blocks})"
            self.violations.append(msg)
            raise ValueError(msg)
        self.blocks[key] = canon

    def fill(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, state: str) -> int:
        lo_x, hi_x = min(int(x1), int(x2)), max(int(x1), int(x2))
        lo_y, hi_y = min(int(y1), int(y2)), max(int(y1), int(y2))
        lo_z, hi_z = min(int(z1), int(z2)), max(int(z1), int(z2))
        if not (self.bounds.contains(lo_x, lo_y, lo_z) and self.bounds.contains(hi_x, hi_y, hi_z)):
            msg = f"Fill out of bounds: ({lo_x},{lo_y},{lo_z})..({hi_x},{hi_y},{hi_z})"
            self.violations.append(msg)
            raise ValueError(msg)
        canon = self._check_material(state)
        is_air = base_block_name(canon) == "air"
        self.ops_count += 1

        if not is_air:
            added = 0
            for x in range(lo_x, hi_x + 1):
                for y in range(lo_y, hi_y + 1):
                    for z in range(lo_z, hi_z + 1):
                        if (x, y, z) not in self.blocks:
                            added += 1
            if len(self.blocks) + added > self.max_blocks:
                msg = f"Fill exceeds block budget ({len(self.blocks) + added} > {self.max_blocks})"
                self.violations.append(msg)
                raise ValueError(msg)

        count = 0
        for x in range(lo_x, hi_x + 1):
            for y in range(lo_y, hi_y + 1):
                for z in range(lo_z, hi_z + 1):
                    if is_air:
                        self.blocks.pop((x, y, z), None)
                    else:
                        self.blocks[(x, y, z)] = canon
                    count += 1
        return count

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
        self.fill(x1, y1, z1, x2, y1, z2, floor)
        self.fill(x1, y2, z1, x2, y2, z2, ceiling)
        self.fill(x1, y1 + 1, z1, x2, y2 - 1, z1, wall)
        self.fill(x1, y1 + 1, z2, x2, y2 - 1, z2, wall)
        self.fill(x1, y1 + 1, z1, x1, y2 - 1, z2, wall)
        self.fill(x2, y1 + 1, z1, x2, y2 - 1, z2, wall)

    def get_block(self, x: int, y: int, z: int) -> str:
        return self.blocks.get((int(x), int(y), int(z)), "minecraft:air")

    def is_passable(self, x: int, y: int, z: int) -> bool:
        return base_block_name(self.get_block(x, y, z)) in PASSABLE_BLOCKS

    def is_solid_support(self, x: int, y: int, z: int) -> bool:
        return not self.is_passable(x, y, z)

    def navigability_bfs(self, spawn: tuple[int, int, int], interior_bounds: Bounds | None = None) -> dict[str, Any]:
        """Deterministic player movement graph BFS (parity with Experiment 5 Mineflayer BFS)."""
        t0 = time.perf_counter()
        ib = interior_bounds or Bounds(
            min_x=self.bounds.min_x + 1,
            max_x=self.bounds.max_x - 1,
            min_y=self.bounds.min_y + 1,
            max_y=self.bounds.max_y - 2,
            min_z=self.bounds.min_z + 1,
            max_z=self.bounds.max_z - 1,
        )

        standable: set[tuple[int, int, int]] = set()
        for x in range(ib.min_x, ib.max_x + 1):
            for y in range(ib.min_y, ib.max_y + 1):
                for z in range(ib.min_z, ib.max_z + 1):
                    if (
                        self.is_solid_support(x, y - 1, z)
                        and self.is_passable(x, y, z)
                        and self.is_passable(x, y + 1, z)
                    ):
                        standable.add((x, y, z))

        def neighbors(x: int, y: int, z: int):
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = x + dx, z + dz
                if (nx, y, nz) in standable:
                    yield (nx, y, nz)
                if (nx, y + 1, nz) in standable and self.is_passable(x, y + 2, z):
                    yield (nx, y + 1, nz)
                for dy in (-1, -2):
                    if (
                        (nx, y + dy, nz) in standable
                        and self.is_passable(nx, y, nz)
                        and self.is_passable(nx, y + 1, nz)
                    ):
                        yield (nx, y + dy, nz)
            for dx, dz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, nz = x + dx, z + dz
                if (
                    (nx, y, nz) in standable
                    and self.is_passable(x + dx, y, z)
                    and self.is_passable(x + dx, y + 1, z)
                    and self.is_passable(x, y, z + dz)
                    and self.is_passable(x, y + 1, z + dz)
                ):
                    yield (nx, y, nz)

        reachable: set[tuple[int, int, int]] = set()
        if spawn in standable:
            q = deque([spawn])
            reachable.add(spawn)
            while q:
                cx, cy, cz = q.popleft()
                for nxt in neighbors(cx, cy, cz):
                    if nxt not in reachable:
                        reachable.add(nxt)
                        q.append(nxt)

        visited_unreach: set[tuple[int, int, int]] = set()
        inaccessible_components = []
        for cell in standable:
            if cell in reachable or cell in visited_unreach:
                continue
            comp = []
            q = deque([cell])
            visited_unreach.add(cell)
            while q:
                cx, cy, cz = q.popleft()
                comp.append((cx, cy, cz))
                for nxt in neighbors(cx, cy, cz):
                    if nxt not in reachable and nxt not in visited_unreach:
                        visited_unreach.add(nxt)
                        q.append(nxt)
            inaccessible_components.append(
                {
                    "cell_count": len(comp),
                    "bbox": {
                        "min": [min(c[0] for c in comp), min(c[1] for c in comp), min(c[2] for c in comp)],
                        "max": [max(c[0] for c in comp), max(c[1] for c in comp), max(c[2] for c in comp)],
                    },
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "compute_ms": elapsed_ms,
            "total_standable_interior_cells": len(standable),
            "reachable_cells": len(reachable),
            "unreachable_cells": len(standable) - len(reachable),
            "reachable_coverage_ratio": round(len(reachable) / max(1, len(standable)), 4),
            "inaccessible_components": inaccessible_components,
        }

    def export_sponge_schem_v2(self, out_path: Path | None = None, max_y_clip: int | None = None) -> bytes:
        """Pure-Python Sponge Schematic v2 (.schem) gzipped NBT serializer."""
        b = self.bounds
        w = b.width
        h = b.height if max_y_clip is None else max(1, min(b.height, max_y_clip - b.min_y + 1))
        l = b.length

        palette: dict[str, int] = {"minecraft:air": 0}
        next_id = 1
        data_bytes = bytearray()

        for dy in range(h):
            y = b.min_y + dy
            for dz in range(l):
                z = b.min_z + dz
                for dx in range(w):
                    x = b.min_x + dx
                    state = self.blocks.get((x, y, z), "minecraft:air")
                    pid = palette.get(state)
                    if pid is None:
                        pid = next_id
                        palette[state] = pid
                        next_id += 1
                    # VarInt encode
                    v = pid
                    while True:
                        if (v & ~0x7F) == 0:
                            data_bytes.append(v)
                            break
                        data_bytes.append((v & 0x7F) | 0x80)
                        v >>= 7

        # Minimal big-endian NBT encoder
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
        w_tag_int("DataVersion", 3700)
        w_tag_short("Width", w)
        w_tag_short("Height", h)
        w_tag_short("Length", l)
        # Offset IntArray [0,0,0]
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
        # Empty BlockEntities & Entities lists (required by Schem-at Nucleation parser)
        for lname in ("BlockEntities", "Entities"):
            buf.append(9)
            w_name(lname)
            buf.append(10)  # compound element type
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

        gz = gzip.compress(bytes(buf))
        if out_path is not None:
            out_path.write_bytes(gz)
        return gz
