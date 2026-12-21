"""Validated decorative Minecraft 1.20.4 entity primitives for MineReconstruct.

Supports static architectural/interior entities that cannot be represented as
Minecraft voxel blocks:
  - `painting`        (framed wall artwork; 30 MC 1.20.4 painting variants)
  - `item_frame`      (wall/floor/ceiling framed items, maps, clocks, plaques)
  - `glow_item_frame` (illuminated item frame)
  - `armor_stand`     (sculptures, busts, mannequins, display stands)
  - `block_display`   (scaled architectural trims, plinths, slender mullions)
  - `item_display`    (tabletop props: vases, books, plates, artifacts)
  - `text_display`    (museum plaques, room signage, labels)

Safety & minimalism invariants:
  - Strictly static decorative entities only (no mobs, projectiles, TNT, or
    command-block minecarts).
  - Strict coordinate bounds, entity budget, identifier regex, and numeric clamps
    so SNBT `/summon` commands are 100% injection-free and Minecraft 1.20.4 valid.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping

from .config import BuildBounds

ALLOWED_DECORATIVE_ENTITIES: frozenset[str] = frozenset(
    {
        "painting",
        "item_frame",
        "glow_item_frame",
        "armor_stand",
        "block_display",
        "item_display",
        "text_display",
    }
)

# Official Minecraft 1.20.4 painting variants (width x height in blocks documented in comments)
PAINTING_VARIANTS: frozenset[str] = frozenset(
    {
        # 1x1
        "kebab",
        "aztec",
        "alban",
        "aztec2",
        "bomb",
        "plant",
        "wasteland",
        # 2x1
        "pool",
        "courbet",
        "sea",
        "sunset",
        "creebet",
        # 1x2
        "wanderer",
        "graham",
        # 2x2
        "match",
        "bust",
        "stage",
        "void",
        "skull_and_roses",
        "wither",
        "earth",
        "wind",
        "water",
        "fire",
        # 4x2
        "fighters",
        # 4x3
        "skeleton",
        "donkey_kong",
        # 4x4
        "pointer",
        "pigscene",
        "burning_skull",
    }
)

_CARDINAL_FACING_TO_PAINTING_BYTE: dict[str, int] = {
    "south": 0,
    "west": 1,
    "north": 2,
    "east": 3,
}

_FACING_TO_ITEM_FRAME_BYTE: dict[str, int] = {
    "down": 0,
    "up": 1,
    "north": 2,
    "south": 3,
    "west": 4,
    "east": 5,
}

_CARDINAL_FACING_TO_YAW: dict[str, float] = {
    "south": 0.0,
    "west": 90.0,
    "north": 180.0,
    "east": 270.0,
}

_ALLOWED_BILLBOARDS: frozenset[str] = frozenset({"fixed", "vertical", "horizontal", "center"})
_ALLOWED_ITEM_DISPLAY_MODES: frozenset[str] = frozenset(
    {"none", "thirdperson_lefthand", "thirdperson_righthand", "firstperson_lefthand", "firstperson_righthand", "head", "gui", "ground", "fixed"}
)
_MC_ID_RE = re.compile(r"^[a-z0-9_]+$")


def _normalize_mc_id(raw: str, *, kind_label: str) -> str:
    from .world import WorldConstraintError

    if not isinstance(raw, str) or not raw.strip():
        raise WorldConstraintError("invalid_entity", f"Empty {kind_label} identifier.")
    s = raw.strip().lower()
    if s.startswith("minecraft:"):
        s = s[len("minecraft:") :]
    if not _MC_ID_RE.match(s):
        raise WorldConstraintError(
            "invalid_entity",
            f"Invalid {kind_label} identifier '{raw}' (must match [a-z0-9_]+).",
        )
    return s


def _clamp_scale(raw: Any) -> list[float]:
    from .world import WorldConstraintError

    if raw is None:
        return [1.0, 1.0, 1.0]
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        v = float(raw)
        if not math.isfinite(v):
            raise WorldConstraintError("invalid_entity", "Non-finite scale value.")
        v = max(0.05, min(4.0, v))
        return [round(v, 3), round(v, 3), round(v, 3)]
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        out: list[float] = []
        for comp in raw:
            v = float(comp)
            if not math.isfinite(v):
                raise WorldConstraintError("invalid_entity", "Non-finite scale component.")
            out.append(round(max(0.05, min(4.0, v)), 3))
        return out
    raise WorldConstraintError(
        "invalid_entity", "scale must be a number or 3-element [sx, sy, sz] list."
    )


def validate_entity_spec(
    entity_type: str,
    x: float,
    y: float,
    z: float,
    *,
    bounds: BuildBounds,
    facing: str = "north",
    properties: Mapping[str, Any] | None = None,
    schema: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate and canonicalize a decorative Minecraft 1.20.4 entity placement."""
    from .world import WorldConstraintError, validate_block_state

    etype = _normalize_mc_id(entity_type, kind_label="entity_type")
    if etype not in ALLOWED_DECORATIVE_ENTITIES:
        raise WorldConstraintError(
            "invalid_entity",
            f"Unsupported entity_type '{etype}'. Allowed decorative entities: "
            f"{sorted(ALLOWED_DECORATIVE_ENTITIES)}",
        )

    fx, fy, fz = float(x), float(y), float(z)
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
        raise WorldConstraintError("out_of_bounds", "Entity coordinates must be finite numbers.")
    ix, iy, iz = math.floor(fx), math.floor(fy), math.floor(fz)
    if not bounds.contains(ix, iy, iz):
        raise WorldConstraintError(
            "out_of_bounds",
            f"Entity position ({fx}, {fy}, {fz}) is outside build bounds "
            f"[{bounds.min_x}..{bounds.max_x}, {bounds.min_y}..{bounds.max_y}, {bounds.min_z}..{bounds.max_z}].",
        )

    fac = str(facing or "north").strip().lower()
    raw_props = dict(properties) if properties is not None else {}
    clean_props: dict[str, Any] = {}

    if etype == "painting":
        if fac not in _CARDINAL_FACING_TO_PAINTING_BYTE:
            raise WorldConstraintError(
                "invalid_entity",
                f"Painting facing must be one of {sorted(_CARDINAL_FACING_TO_PAINTING_BYTE)}, got '{fac}'.",
            )
        variant = _normalize_mc_id(str(raw_props.get("variant", "kebab")), kind_label="painting variant")
        if variant not in PAINTING_VARIANTS:
            raise WorldConstraintError(
                "invalid_entity",
                f"Unknown MC 1.20.4 painting variant '{variant}'. Valid: {sorted(PAINTING_VARIANTS)}",
            )
        clean_props["variant"] = f"minecraft:{variant}"
        fx, fy, fz = float(ix), float(iy), float(iz)

    elif etype in ("item_frame", "glow_item_frame"):
        if fac not in _FACING_TO_ITEM_FRAME_BYTE:
            raise WorldConstraintError(
                "invalid_entity",
                f"Item frame facing must be one of {sorted(_FACING_TO_ITEM_FRAME_BYTE)}, got '{fac}'.",
            )
        if raw_props.get("item"):
            clean_props["item"] = f"minecraft:{_normalize_mc_id(str(raw_props['item']), kind_label='item')}"
        rot = int(raw_props.get("rotation", 0)) % 8
        clean_props["rotation"] = rot
        clean_props["invisible"] = bool(raw_props.get("invisible", False))
        clean_props["fixed"] = bool(raw_props.get("fixed", True))
        fx, fy, fz = float(ix), float(iy), float(iz)

    elif etype == "armor_stand":
        yaw = float(raw_props.get("yaw", _CARDINAL_FACING_TO_YAW.get(fac, 180.0))) % 360.0
        clean_props["yaw"] = round(yaw, 2)
        clean_props["small"] = bool(raw_props.get("small", False))
        clean_props["show_arms"] = bool(raw_props.get("show_arms", True))
        clean_props["no_base_plate"] = bool(raw_props.get("no_base_plate", False))
        clean_props["invisible"] = bool(raw_props.get("invisible", False))
        clean_props["no_gravity"] = bool(raw_props.get("no_gravity", True))
        for slot in ("head_item", "chest_item", "legs_item", "feet_item", "mainhand_item", "offhand_item"):
            if raw_props.get(slot):
                clean_props[slot] = f"minecraft:{_normalize_mc_id(str(raw_props[slot]), kind_label=slot)}"

    elif etype == "block_display":
        raw_bs = str(raw_props.get("block_state", "quartz_block"))
        clean_props["block_state"] = validate_block_state(raw_bs, schema=schema)
        clean_props["scale"] = _clamp_scale(raw_props.get("scale"))
        clean_props["yaw"] = round(float(raw_props.get("yaw", _CARDINAL_FACING_TO_YAW.get(fac, 0.0))) % 360.0, 2)
        clean_props["pitch"] = round(max(-90.0, min(90.0, float(raw_props.get("pitch", 0.0)))), 2)

    elif etype == "item_display":
        raw_item = str(raw_props.get("item", "flower_pot"))
        clean_props["item"] = f"minecraft:{_normalize_mc_id(raw_item, kind_label='item')}"
        mode = str(raw_props.get("item_display", "fixed")).strip().lower()
        if mode not in _ALLOWED_ITEM_DISPLAY_MODES:
            raise WorldConstraintError(
                "invalid_entity",
                f"Invalid item_display mode '{mode}'. Allowed: {sorted(_ALLOWED_ITEM_DISPLAY_MODES)}",
            )
        clean_props["item_display"] = mode
        clean_props["scale"] = _clamp_scale(raw_props.get("scale"))
        clean_props["yaw"] = round(float(raw_props.get("yaw", _CARDINAL_FACING_TO_YAW.get(fac, 0.0))) % 360.0, 2)
        clean_props["pitch"] = round(max(-90.0, min(90.0, float(raw_props.get("pitch", 0.0)))), 2)

    elif etype == "text_display":
        text = str(raw_props.get("text", "")).replace("\n", " ").strip()[:160]
        if not text:
            raise WorldConstraintError("invalid_entity", "text_display requires non-empty `properties.text`.")
        billboard = str(raw_props.get("billboard", "fixed")).strip().lower()
        if billboard not in _ALLOWED_BILLBOARDS:
            raise WorldConstraintError(
                "invalid_entity",
                f"Invalid text_display billboard '{billboard}'. Allowed: {sorted(_ALLOWED_BILLBOARDS)}",
            )
        clean_props["text"] = text
        clean_props["billboard"] = billboard
        clean_props["scale"] = _clamp_scale(raw_props.get("scale", [0.6, 0.6, 0.6]))
        clean_props["yaw"] = round(float(raw_props.get("yaw", _CARDINAL_FACING_TO_YAW.get(fac, 0.0))) % 360.0, 2)
        clean_props["pitch"] = round(max(-90.0, min(90.0, float(raw_props.get("pitch", 0.0)))), 2)
        if "background" in raw_props and raw_props["background"] is not None:
            clean_props["background"] = int(raw_props["background"])

    return {
        "entity_type": f"minecraft:{etype}",
        "x": round(fx, 3),
        "y": round(fy, 3),
        "z": round(fz, 3),
        "facing": fac,
        "properties": clean_props,
    }


def _snbt_transform(scale: list[float]) -> str:
    sx, sy, sz = scale
    return (
        "transformation:{left_rotation:[0.0f,0.0f,0.0f,1.0f],"
        "right_rotation:[0.0f,0.0f,0.0f,1.0f],"
        "translation:[0.0f,0.0f,0.0f],"
        f"scale:[{sx}f,{sy}f,{sz}f]}}"
    )


def _snbt_item(item_id: str | None) -> str:
    if not item_id:
        return "{}"
    return f'{{id:"{item_id}",Count:1b}}'


def entity_to_rcon_summon(
    entity: Mapping[str, Any],
    *,
    origin: tuple[int, int, int] = (0, -60, 0),
) -> str:
    """Convert a validated canonical entity dict into a Minecraft 1.20.4 `/summon` command."""
    from .world import parse_block_state

    ox, oy, oz = origin
    etype = str(entity["entity_type"])
    short = etype[len("minecraft:") :] if etype.startswith("minecraft:") else etype
    wx = ox + float(entity["x"])
    wy = oy + float(entity["y"])
    wz = oz + float(entity["z"])
    fac = str(entity.get("facing", "north"))
    props = entity.get("properties") or {}

    if short == "painting":
        fbyte = _CARDINAL_FACING_TO_PAINTING_BYTE.get(fac, 2)
        variant = props.get("variant", "minecraft:kebab")
        return (
            f"summon minecraft:painting {int(math.floor(wx))} {int(math.floor(wy))} {int(math.floor(wz))} "
            f'{{facing:{fbyte}b,variant:"{variant}"}}'
        )

    if short in ("item_frame", "glow_item_frame"):
        fbyte = _FACING_TO_ITEM_FRAME_BYTE.get(fac, 2)
        parts = [
            f"Facing:{fbyte}b",
            f"Fixed:{1 if props.get('fixed', True) else 0}b",
            f"Invisible:{1 if props.get('invisible', False) else 0}b",
            f"ItemRotation:{int(props.get('rotation', 0)) % 8}b",
        ]
        if props.get("item"):
            parts.append(f'Item:{{id:"{props["item"]}",Count:1b}}')
        return (
            f"summon minecraft:{short} {int(math.floor(wx))} {int(math.floor(wy))} {int(math.floor(wz))} "
            f"{{{','.join(parts)}}}"
        )

    if short == "armor_stand":
        armor = [
            _snbt_item(props.get("feet_item")),
            _snbt_item(props.get("legs_item")),
            _snbt_item(props.get("chest_item")),
            _snbt_item(props.get("head_item")),
        ]
        hands = [
            _snbt_item(props.get("mainhand_item")),
            _snbt_item(props.get("offhand_item")),
        ]
        nbt = (
            f"NoGravity:{1 if props.get('no_gravity', True) else 0}b,"
            f"Invulnerable:1b,"
            f"ShowArms:{1 if props.get('show_arms', True) else 0}b,"
            f"Small:{1 if props.get('small', False) else 0}b,"
            f"NoBasePlate:{1 if props.get('no_base_plate', False) else 0}b,"
            f"Invisible:{1 if props.get('invisible', False) else 0}b,"
            f"Rotation:[{float(props.get('yaw', 180.0))}f,0.0f],"
            f"ArmorItems:[{','.join(armor)}],"
            f"HandItems:[{','.join(hands)}]"
        )
        return f"summon minecraft:armor_stand {wx:.3f} {wy:.3f} {wz:.3f} {{{nbt}}}"

    if short == "block_display":
        bname, bprops = parse_block_state(str(props.get("block_state", "minecraft:quartz_block")))
        if bprops:
            pstr = ",".join(f'{k}:"{v}"' for k, v in sorted(bprops.items()))
            bs_nbt = f'block_state:{{Name:"minecraft:{bname}",Properties:{{{pstr}}}}}'
        else:
            bs_nbt = f'block_state:{{Name:"minecraft:{bname}"}}'
        scale = props.get("scale", [1.0, 1.0, 1.0])
        yaw = float(props.get("yaw", 0.0))
        pitch = float(props.get("pitch", 0.0))
        return (
            f"summon minecraft:block_display {wx:.3f} {wy:.3f} {wz:.3f} "
            f"{{{bs_nbt},Rotation:[{yaw}f,{pitch}f],{_snbt_transform(scale)}}}"
        )

    if short == "item_display":
        item = props.get("item", "minecraft:flower_pot")
        mode = props.get("item_display", "fixed")
        scale = props.get("scale", [1.0, 1.0, 1.0])
        yaw = float(props.get("yaw", 0.0))
        pitch = float(props.get("pitch", 0.0))
        return (
            f"summon minecraft:item_display {wx:.3f} {wy:.3f} {wz:.3f} "
            f'{{item:{{id:"{item}",Count:1b}},item_display:"{mode}",'
            f"Rotation:[{yaw}f,{pitch}f],{_snbt_transform(scale)}}}"
        )

    if short == "text_display":
        text_json = json.dumps({"text": str(props.get("text", ""))})
        # Escape single quotes for SNBT single-quoted string
        safe_json = text_json.replace("\\", "\\\\").replace("'", "\\'")
        billboard = props.get("billboard", "fixed")
        scale = props.get("scale", [0.6, 0.6, 0.6])
        yaw = float(props.get("yaw", 0.0))
        pitch = float(props.get("pitch", 0.0))
        bg_part = f",background:{int(props['background'])}" if "background" in props else ""
        return (
            f"summon minecraft:text_display {wx:.3f} {wy:.3f} {wz:.3f} "
            f"{{text:'{safe_json}',billboard:\"{billboard}\"{bg_part},"
            f"Rotation:[{yaw}f,{pitch}f],{_snbt_transform(scale)}}}"
        )

    raise ValueError(f"Unsupported entity type for RCON summon: {etype}")


def entities_to_rcon_commands(
    entities: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] | None,
    *,
    origin: tuple[int, int, int] = (0, -60, 0),
) -> list[str]:
    """Generate ordered RCON `/summon` commands for all decorative entities."""
    if not entities:
        return []
    return [entity_to_rcon_summon(e, origin=origin) for e in entities]
