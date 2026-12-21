#!/usr/bin/env python3
"""Capture the reference-aligned Apple Cotai view and a walkable aisle route."""

from math import floor

from record_finale import record
from record_robot_build import APPLE, RUNS, SHOWCASE_DIR, CameraShot, parse_sponge_schem_v2

FRAMES = 96
PATH = ((10.5, 19.5), (7.5, 18.7), (7.5, 15.7), (7.5, 11.5))


def shots():
    _, _, _, blocks = parse_sponge_schem_v2(RUNS / APPLE / "reconstruction.schem")
    result = []
    for frame in range(FRAMES):
        t = frame / (FRAMES - 1)
        weights = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
        x, z = (sum(weight * value for weight, value in zip(weights, axis, strict=True))
                for axis in zip(*PATH, strict=True))
        # Check a player's footprint and headroom as well as the camera point.
        for dx in (-0.3, 0.3):
            for dz in (-0.3, 0.3):
                cell = floor(x + dx), floor(z + dz)
                if any((cell[0], y, cell[1]) in blocks for y in (1, 2)):
                    raise ValueError(f"Aisle route is blocked on frame {frame} at {cell}")
        glance = t * t * (3 - 2 * t)
        target = (10.5 + 1.1 * glance, 2.4 + 0.5 * glance, 1 + 9.65 * glance)
        result.append(CameraShot(f"frame_{frame:04d}", (x, 2.62, z), target))
    return result


if __name__ == "__main__":
    record(APPLE, shots(), SHOWCASE_DIR / "apple_cotai_aisle_walkthrough_3p2s.mp4")
