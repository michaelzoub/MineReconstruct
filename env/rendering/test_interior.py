"""Shared architectural test interior for comparing Evaluation and Showcase rendering modes.

Builds a compact 12x7x12 contemporary architectural interior containing:
  - Wood: oak_planks, spruce_planks, stripped_oak_log, oak_slab, spruce_slab, oak_trapdoor
  - Concrete: white_concrete, light_gray_concrete, gray_concrete
  - Glass: glass, light_gray_stained_glass
  - Stairs: spruce_stairs, smooth_quartz_stairs, oak_stairs
  - Slabs: smooth_quartz_slab, oak_slab, spruce_slab
  - Lighting: lantern[hanging=true], sea_lantern, end_rod, glowstone
  - Decorative blocks: bookshelf, white_carpet, terracotta/quartz plinth, potted_fern,
    oak_leaves planter, iron_bars railing, crafting_table, cauldron

Exports the EXACT same voxel dictionary to:
  1. Sponge Schematic v2 (.schem) — full and ceiling-cutaway — for Evaluation mode.
  2. Minecraft 1.20.4 RCON /fill + /setblock commands — for Showcase mode (live client).
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SceneBounds:
    min_x: int = 0
    max_x: int = 11
    min_y: int = 0
    max_y: int = 6
    min_z: int = 0
    max_z: int = 11

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def length(self) -> int:
        return self.max_z - self.min_z + 1


def build_test_interior() -> tuple[dict[tuple[int, int, int], str], SceneBounds]:
    """Construct the deterministic 12x7x12 architectural test interior."""
    bounds = SceneBounds()
    blocks: dict[tuple[int, int, int], str] = {}

    def put(x: int, y: int, z: int, state: str) -> None:
        s = state if state.startswith("minecraft:") else f"minecraft:{state}"
        if s == "minecraft:air":
            blocks.pop((x, y, z), None)
        else:
            blocks[(x, y, z)] = s

    def fill(x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, state: str) -> None:
        for x in range(min(x1, x2), max(x1, x2) + 1):
            for y in range(min(y1, y2), max(y1, y2) + 1):
                for z in range(min(z1, z2), max(z1, z2) + 1):
                    put(x, y, z, state)

    # 1. Floor (y=0): warm oak planks with spruce perimeter border
    fill(0, 0, 0, 11, 0, 11, "oak_planks")
    fill(0, 0, 0, 11, 0, 0, "spruce_planks")
    fill(0, 0, 11, 11, 0, 11, "spruce_planks")
    fill(0, 0, 0, 0, 0, 11, "spruce_planks")
    fill(11, 0, 0, 11, 0, 11, "spruce_planks")

    # 2. Structural walls (y=1..5)
    # North wall (z=0): white concrete with tall floor-to-ceiling glass curtain window
    fill(0, 1, 0, 11, 5, 0, "white_concrete")
    fill(2, 1, 0, 8, 4, 0, "glass")
    # Vertical concrete mullions
    fill(5, 1, 0, 5, 4, 0, "gray_concrete")

    # West wall (x=0): architectural light-gray concrete + built-in bookshelf niche
    fill(0, 1, 1, 0, 5, 10, "light_gray_concrete")
    fill(0, 1, 3, 0, 4, 7, "bookshelf")
    # Recessed glowstone accent behind top shelf cornice
    fill(0, 4, 3, 0, 4, 7, "spruce_slab[type=top]")

    # East wall (x=11): gray concrete feature wall + vertical wood slat accent + window
    fill(11, 1, 1, 11, 5, 10, "gray_concrete")
    fill(11, 1, 2, 11, 4, 4, "glass")
    for z in (6, 8):
        fill(10, 1, z, 10, 5, z, "stripped_oak_log[axis=y]")
    # Hidden warm glowstone behind slats on wall face
    put(11, 2, 7, "glowstone")
    put(11, 4, 7, "glowstone")

    # South wall (z=11): white concrete with entry opening (walkable doorway)
    fill(0, 1, 11, 11, 5, 11, "white_concrete")
    fill(2, 1, 11, 3, 3, 11, "air")
    put(2, 4, 11, "smooth_quartz_slab[type=top]")
    put(3, 4, 11, "smooth_quartz_slab[type=top]")

    # 3. Ceiling (y=6) with exposed oak beams, skylight, and recessed sea_lantern cove
    fill(0, 6, 0, 11, 6, 11, "white_concrete")
    # Exposed wood beams running east-west at y=5
    for z in (3, 7):
        fill(1, 5, z, 10, 5, z, "stripped_oak_log[axis=x]")
    # Skylight opening letting sunlight stream down onto the lounge & stair platform
    fill(3, 6, 2, 6, 6, 4, "glass")
    # Recessed cove lighting strip
    put(2, 6, 5, "sea_lantern")
    put(2, 6, 6, "sea_lantern")
    put(8, 6, 5, "sea_lantern")
    put(8, 6, 6, "sea_lantern")

    # 4. Raised mezzanine / reading landing on the north-east side (stairs + slabs + railing)
    fill(7, 1, 1, 10, 1, 4, "smooth_quartz_slab[type=top]")
    # Approach stairs facing east & north
    put(6, 1, 2, "smooth_quartz_stairs[facing=east,half=bottom]")
    put(6, 1, 3, "smooth_quartz_stairs[facing=east,half=bottom]")
    put(8, 1, 5, "spruce_stairs[facing=north,half=bottom]")
    put(9, 1, 5, "spruce_stairs[facing=north,half=bottom]")
    # Sleek iron bar balustrade along platform edge
    put(7, 2, 4, "iron_bars")
    put(10, 2, 4, "iron_bars")
    # Modern sculptural plinth + potted fern on landing
    put(9, 2, 2, "chiseled_quartz_block")
    put(9, 3, 2, "potted_fern")

    # 5. Lounge area (center-west): carpet rug, stair-block sofa, slab coffee table
    fill(2, 1, 5, 6, 1, 8, "white_carpet")
    # L-shaped modern sofa using oak_stairs
    put(2, 1, 6, "oak_stairs[facing=west,half=bottom]")
    put(2, 1, 7, "oak_stairs[facing=west,half=bottom]")
    put(2, 1, 8, "oak_stairs[facing=south,half=bottom]")
    put(3, 1, 8, "oak_stairs[facing=south,half=bottom]")
    put(4, 1, 8, "oak_stairs[facing=south,half=bottom]")
    # Low coffee table using spruce slabs + terracotta accent centerpiece
    put(4, 1, 6, "spruce_slab[type=bottom]")
    put(5, 1, 6, "spruce_slab[type=bottom]")
    put(5, 1, 7, "spruce_slab[type=bottom]")
    put(4, 1, 7, "oak_slab[type=bottom]")

    # 6. Credenza / architectural desk along south-east wall (slabs + decorative blocks)
    fill(6, 1, 10, 9, 1, 10, "spruce_slab[type=top]")
    put(6, 1, 10, "crafting_table")
    put(9, 1, 10, "spruce_planks")
    put(7, 2, 10, "potted_oak_sapling")
    put(8, 2, 10, "lantern[hanging=false]")

    # 7. Indoor planter box under north window (wood + leaves decorative accent)
    put(2, 1, 1, "spruce_planks")
    put(3, 1, 1, "spruce_planks")
    put(2, 2, 1, "oak_leaves[persistent=true]")
    put(3, 2, 1, "oak_leaves[persistent=true]")
    put(2, 3, 1, "oak_leaves[persistent=true]")

    # 8. Hanging pendant lanterns & vertical modern sconce lighting
    put(4, 5, 6, "chain[axis=y]")
    put(4, 4, 6, "lantern[hanging=true]")
    put(8, 5, 2, "chain[axis=y]")
    put(8, 4, 2, "lantern[hanging=true]")
    # Modern vertical end_rod sconces flanking the bookshelves
    put(1, 3, 2, "end_rod[facing=up]")
    put(1, 3, 8, "end_rod[facing=up]")

    # 9. Architectural wall shelf above credenza
    fill(6, 3, 10, 9, 3, 10, "oak_trapdoor[facing=north,half=top,open=false]")

    return blocks, bounds


def export_sponge_schem_v2(
    blocks: dict[tuple[int, int, int], str],
    bounds: SceneBounds,
    out_path: Path | None = None,
    max_y_clip: int | None = None,
) -> bytes:
    """Serialize voxel map to Sponge Schematic v2 (.schem) gzipped NBT."""
    w = bounds.width
    h = bounds.height if max_y_clip is None else max(1, min(bounds.height, max_y_clip - bounds.min_y + 1))
    l = bounds.length

    palette: dict[str, int] = {"minecraft:air": 0}
    next_id = 1
    data_bytes = bytearray()

    for dy in range(h):
        y = bounds.min_y + dy
        for dz in range(l):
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

    buf.append(10)
    w_name("Schematic")
    w_tag_int("Version", 2)
    w_tag_int("DataVersion", 3700)
    w_tag_short("Width", w)
    w_tag_short("Height", h)
    w_tag_short("Length", l)
    buf.append(11)
    w_name("Offset")
    buf.extend(struct.pack(">i3i", 3, 0, 0, 0))
    w_tag_int("PaletteMax", next_id)

    buf.append(10)
    w_name("Palette")
    for k, v in palette.items():
        w_tag_int(k, v)
    buf.append(0)

    buf.append(7)
    w_name("BlockData")
    buf.extend(struct.pack(">i", len(data_bytes)))
    buf.extend(data_bytes)

    for lname in ("BlockEntities", "Entities"):
        buf.append(9)
        w_name(lname)
        buf.append(10)
        buf.extend(struct.pack(">i", 0))

    buf.append(10)
    w_name("Metadata")
    w_tag_int("WEOffsetX", 0)
    w_tag_int("WEOffsetY", 0)
    w_tag_int("WEOffsetZ", 0)
    buf.append(0)
    buf.append(0)

    gz = gzip.compress(bytes(buf))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(gz)
    return gz


def to_rcon_commands(
    blocks: dict[tuple[int, int, int], str],
    bounds: SceneBounds,
    origin: tuple[int, int, int] = (0, -60, 0),
) -> list[str]:
    """Generate Minecraft 1.20.4 RCON commands placing the exact same voxels at `origin`.

    Places structural blocks first, then support-dependent blocks (carpets, pots,
    lanterns, end_rods, trapdoors) so Minecraft never pops blocks during placement.
    """
    ox, oy, oz = origin
    cmds = [
        # Clear bounding volume + generous skylight space above
        f"fill {ox + bounds.min_x} {oy + bounds.min_y} {oz + bounds.min_z} "
        f"{ox + bounds.max_x} {oy + bounds.max_y + 4} {oz + bounds.max_z} minecraft:air"
    ]

    dependent_keywords = (
        "carpet",
        "lantern",
        "potted_",
        "flower_pot",
        "end_rod",
        "chain",
        "trapdoor",
        "torch",
        "fern",
        "azalea",
        "pressure_plate",
        "candle",
        "pane",
        "bars",
        "skull",
        "vine",
    )

    def _is_dep(state: str) -> bool:
        return any(kw in state for kw in dependent_keywords)

    for want_dep in (False, True):
        for y in range(bounds.min_y, bounds.max_y + 1):
            for z in range(bounds.min_z, bounds.max_z + 1):
                x = bounds.min_x
                while x <= bounds.max_x:
                    st = blocks.get((x, y, z))
                    if st is None or _is_dep(st) != want_dep:
                        x += 1
                        continue
                    end_x = x
                    while end_x + 1 <= bounds.max_x and blocks.get((end_x + 1, y, z)) == st:
                        end_x += 1
                    if end_x > x:
                        cmds.append(
                            f"fill {ox + x} {oy + y} {oz + z} {ox + end_x} {oy + y} {oz + z} {st} replace"
                        )
                    else:
                        cmds.append(f"setblock {ox + x} {oy + y} {oz + z} {st} replace")
                    x = end_x + 1

    return cmds


if __name__ == "__main__":
    blocks, bounds = build_test_interior()
    out = Path(__file__).resolve().parent / "samples" / "test_interior.schem"
    raw = export_sponge_schem_v2(blocks, bounds, out)
    cut = export_sponge_schem_v2(
        blocks, bounds, out.with_name("test_interior_cutaway.schem"), max_y_clip=bounds.max_y - 1
    )
    print(f"Built test interior: {len(blocks)} blocks, full={len(raw)}B, cutaway={len(cut)}B")
