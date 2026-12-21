#!/usr/bin/env python3
"""Capture a short eye-level turn through the Kyoto courtyard."""

from math import cos, floor, radians, sin

from record_finale import record
from record_ranked_builds import KYOTO
from record_robot_build import RUNS, SHOWCASE_DIR, CameraShot, parse_sponge_schem_v2

FRAMES = 75


def shots():
    _, _, _, blocks = parse_sponge_schem_v2(RUNS / KYOTO / "reconstruction.schem")
    result = []
    for frame in range(FRAMES):
        t = frame / (FRAMES - 1)
        t = t * t * (3 - 2 * t)
        angle = radians(-28 + 58 * t)
        position = (11 + 5.4 * sin(angle), 2.72, 12 + 5.4 * cos(angle))
        if any((floor(position[0] + dx), 2, floor(position[2] + dz)) in blocks
               for dx in (-0.22, 0.22) for dz in (-0.22, 0.22)):
            raise ValueError(f"Kyoto camera path clips a block at frame {frame}")
        target = (10.1 - 0.8 * t, 2.05 + 0.25 * t, 10 - 0.8 * t)
        result.append(CameraShot(f"frame_{frame:04d}", position, target))
    return result


if __name__ == "__main__":
    record(KYOTO, shots(), SHOWCASE_DIR / "kyoto_courtyard_turn_2p5s.mp4")
