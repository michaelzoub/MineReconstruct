"""Rendering mode configurations for MineReconstruct.

Defines two distinct rendering modes operating over the exact same Minecraft
world geometry (without adding or altering any blocks):

  1. EVALUATION ("evaluation"):
     - Standardized vanilla textures
     - Neutral, deterministic lighting
     - Reproducible camera viewpoints + ceiling cutaways
     - Fast headless rendering suitable for automated, parallel evaluation

  2. SHOWCASE ("showcase"):
     - ModernArch 128x resource pack
     - Rethinking Voxels shaders via Fabric + Sodium + Iris
     - High-resolution captures (1920x1080 default)
     - Cinematic camera paths + matching comparison viewpoints
     - Runs a real Minecraft 1.20.4 Fabric client for architectural visualizations
"""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass, field
from typing import Literal

RenderModeName = Literal["evaluation", "showcase"]


@dataclass(frozen=True)
class CameraShot:
    """World-local camera pose (in scene coordinates, before world origin offset)."""

    name: str
    pos: tuple[float, float, float]
    target: tuple[float, float, float]
    fov: float = 75.0
    preset: Literal["perspective", "isometric"] = "perspective"
    cutaway: bool = False
    iso_pitch: float = 35.264
    iso_yaw: float = 45.0

    def to_mc_yaw_pitch(self) -> tuple[float, float]:
        """Convert (pos -> target) vector into Minecraft player (yaw, pitch) degrees.

        Minecraft coordinate convention:
          +Z is yaw 0 (South), -X is yaw 90 (West), -Z is yaw 180 (North), +X is yaw -90 (East).
          pitch -90 looks straight up, +90 looks straight down.
        """
        dx = self.target[0] - self.pos[0]
        dy = self.target[1] - self.pos[1]
        dz = self.target[2] - self.pos[2]
        horiz = math.hypot(dx, dz)
        yaw = math.degrees(math.atan2(-dx, dz))
        pitch = math.degrees(-math.atan2(dy, max(horiz, 1e-6)))
        return round(yaw, 2), round(pitch, 2)


@dataclass(frozen=True)
class RenderingModeConfig:
    """Configuration for a rendering mode."""

    mode: RenderModeName
    backend: Literal["schematic_headless", "minecraft_fabric_client"]
    width: int
    height: int
    resource_pack: str
    shader_pack: str | None
    time_of_day: int
    neutral_lighting: bool
    enable_ssao: bool
    supports_cinematic_path: bool
    description: str


EVALUATION_MODE = RenderingModeConfig(
    mode="evaluation",
    backend="schematic_headless",
    width=800,
    height=600,
    resource_pack="vanilla",
    shader_pack=None,
    time_of_day=6000,
    neutral_lighting=True,
    enable_ssao=True,
    supports_cinematic_path=False,
    description=(
        "Standardized vanilla textures, neutral deterministic lighting, fixed 800x600 "
        "resolution, reproducible cameras + cutaways, optimized for fast parallel eval."
    ),
)

DEFAULT_SHOWCASE_SHADER = (
    "rethinking-voxels_beta18d"
    if platform.system().lower() == "darwin"
    else "rethinking-voxels_r0.1-beta9"
)

SHOWCASE_MODE = RenderingModeConfig(
    mode="showcase",
    backend="minecraft_fabric_client",
    width=1920,
    height=1080,
    resource_pack="ModernArch R304 [1.20.3-1.21.2] [128x].zip",
    shader_pack=DEFAULT_SHOWCASE_SHADER,
    time_of_day=2400,  # Warm morning sun angle streaming through window & skylight
    neutral_lighting=False,
    enable_ssao=True,
    supports_cinematic_path=True,
    description=(
        "ModernArch 128x PBR textures + Rethinking Voxels shaders via Fabric 1.20.4 "
        "(Sodium + Iris), high-resolution 1080p captures & cinematic camera paths."
    ),
)

RENDERING_MODES: dict[RenderModeName, RenderingModeConfig] = {
    "evaluation": EVALUATION_MODE,
    "showcase": SHOWCASE_MODE,
}


# Canonical comparison shots for the 12x7x12 test interior (used by BOTH modes)
TEST_INTERIOR_COMPARISON_SHOTS: list[CameraShot] = [
    CameraShot(
        name="01_main_interior",
        pos=(2.5, 2.7, 9.6),
        target=(6.8, 2.0, 2.2),
        fov=75.0,
    ),
    CameraShot(
        name="02_lounge_and_bookshelves",
        pos=(9.2, 2.7, 8.8),
        target=(1.8, 2.1, 4.8),
        fov=75.0,
    ),
    CameraShot(
        name="03_mezzanine_and_window",
        pos=(3.2, 2.5, 7.2),
        target=(8.5, 2.3, 1.8),
        fov=75.0,
    ),
]

# Extra evaluation-only structural cutaway shots
TEST_INTERIOR_CUTAWAY_SHOTS: list[CameraShot] = [
    CameraShot(
        name="04_top_down_cutaway",
        pos=(6.0, 16.5, 6.4),
        target=(6.0, 1.0, 6.0),
        fov=52.0,
        cutaway=True,
    ),
    CameraShot(
        name="05_isometric_cutaway",
        pos=(16.0, 14.0, 16.0),
        target=(6.0, 2.0, 6.0),
        preset="isometric",
        cutaway=True,
    ),
]


def interpolate_cinematic_path(
    keyframes: list[CameraShot], steps_per_segment: int = 8
) -> list[CameraShot]:
    """Generate smooth Catmull-Rom / ease-in-out cinematic camera waypoints."""
    if len(keyframes) < 2:
        return list(keyframes)
    out: list[CameraShot] = []
    frame_idx = 0
    for seg in range(len(keyframes) - 1):
        a = keyframes[seg]
        b = keyframes[seg + 1]
        for step in range(steps_per_segment):
            t = step / steps_per_segment
            # Smoothstep easing for architectural glide
            s = t * t * (3.0 - 2.0 * t)
            pos = tuple(a.pos[i] + (b.pos[i] - a.pos[i]) * s for i in range(3))
            tgt = tuple(a.target[i] + (b.target[i] - a.target[i]) * s for i in range(3))
            fov = a.fov + (b.fov - a.fov) * s
            out.append(
                CameraShot(
                    name=f"cine_{frame_idx:03d}",
                    pos=(round(pos[0], 3), round(pos[1], 3), round(pos[2], 3)),
                    target=(round(tgt[0], 3), round(tgt[1], 3), round(tgt[2], 3)),
                    fov=round(fov, 2),
                )
            )
            frame_idx += 1
    last = keyframes[-1]
    out.append(
        CameraShot(
            name=f"cine_{frame_idx:03d}",
            pos=last.pos,
            target=last.target,
            fov=last.fov,
        )
    )
    return out
