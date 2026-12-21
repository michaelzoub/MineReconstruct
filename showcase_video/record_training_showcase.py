#!/usr/bin/env python3
"""Recapture the two showcase turns and the Apple Cotai evaluation example."""

from math import cos, floor, radians, sin

from record_finale import record
from record_ranked_builds import KYOTO
from record_robot_build import (
    APPLE, FPS, PACK_NAME, RUNS, SHOWCASE_DIR, CameraShot,
    parse_sponge_schem_v2, record_build, write_pack,
)

TURN_FRAMES = 90
KYOTO_HANDLE_FRAMES = 12
TURN_DEGREES_PER_SECOND = 25
APPLE_TURN = SHOWCASE_DIR / "apple_cotai_training_intro_3s.mp4"
KYOTO_TURN = SHOWCASE_DIR / "kyoto_training_intro_with_handles.mp4"
EVAL_BUILD = SHOWCASE_DIR / "apple_cotai_training_eval_build_4k.mp4"


def turn(slug, *, center, radius, eye_y, aim, start_deg, handles=0):
    _, _, _, blocks = parse_sponge_schem_v2(RUNS / slug / "reconstruction.schem")
    cx, cz = center
    result = []
    for frame in range(TURN_FRAMES + 2 * handles):
        angle = radians(start_deg + (frame - handles) * TURN_DEGREES_PER_SECOND / FPS)
        x, z = cx + radius * sin(angle), cz + radius * cos(angle)
        if any((floor(x + dx), floor(eye_y), floor(z + dz)) in blocks
               for dx in (-0.22, 0.22) for dz in (-0.22, 0.22)):
            raise ValueError(f"{slug} camera clips a block at frame {frame}")
        result.append(CameraShot(f"frame_{frame:04d}", (x, eye_y, z), aim))
    return result


def main():
    if not APPLE_TURN.is_file():
        record(APPLE, turn(APPLE, center=(11, 11), radius=6.9, eye_y=3.35,
                           aim=(11, 3.3, 11), start_deg=-39), APPLE_TURN)
    if not KYOTO_TURN.is_file():
        record(KYOTO, turn(KYOTO, center=(11, 12), radius=5.4, eye_y=2.72,
                           aim=(10.25, 2.15, 10), start_deg=-34,
                           handles=KYOTO_HANDLE_FRAMES), KYOTO_TURN)
    if not EVAL_BUILD.is_file():
        pack = SHOWCASE_DIR / PACK_NAME
        write_pack(pack)
        record_build(pack, EVAL_BUILD)


if __name__ == "__main__":
    main()
