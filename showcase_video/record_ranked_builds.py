#!/usr/bin/env python3
"""Record the additional ranked interiors and the Kyoto intro orbit."""

from math import cos, sin, tau

from record_finale import record
from record_robot_build import (
    BUILD_FRAMES, INTRO_FRAMES, PACK_NAME, SHOWCASE_DIR, CameraShot, record_build, write_pack,
)

RATTAN = "contemporary_easy_rattan_garden_study"
FOREST = "brutalism_easy_concrete_forest_living"
KYOTO = "japanese_hard_courtyard_interior"

# Opening floor patch, close camera, room camera start/end, and interior aim.
ROOMS = {
    RATTAN: (6, 10, (7.2, 3.28, 11.73), (6.2, 3.65, 11.3), (7.55, 3.25, 11.45), (7.5, 2.25, 4.4), 6),
    FOREST: (8, 18, (9.1, 3.1, 20.15), (7.2, 4.0, 19.5), (9.3, 3.2, 18.85), (9.5, 2.55, 8.2), 7),
}


def record_ranked(slug):
    x, z, close, start, end, target, roof = ROOMS[slug]
    opening = [(xx, 0, zz) for zz in (z, z - 1) for xx in range(x, x + 4)]

    def shot(frame):
        if frame < INTRO_FRAMES:
            return CameraShot(f"frame_{frame:04d}", close, (x + 1.7, 1.38, z - 0.45))
        t = min((frame - INTRO_FRAMES) / (BUILD_FRAMES - INTRO_FRAMES), 1.0)
        t = t * t * (3 - 2 * t)
        eye = tuple(a + (b - a) * t for a, b in zip(start, end, strict=True))
        return CameraShot(f"frame_{frame:04d}", eye, target)

    output = SHOWCASE_DIR / f"{slug}_crt_build_4k.mp4"
    if not output.is_file():
        pack = SHOWCASE_DIR / PACK_NAME
        write_pack(pack)
        print(f"Recording {slug}", flush=True)
        record_build(pack, output, slug=slug, opening_tiles=opening, camera_for_frame=shot, roof_y=roof)


def kyoto_orbit():
    output = SHOWCASE_DIR / "kyoto_machiya_orbit_2s.mp4"
    if output.is_file():
        return
    shots = []
    frames = 60
    for i in range(frames):
        theta = tau * i / (frames - 1)
        pos = (11 + 4.7 * sin(theta), 3.7, 12 + 5.4 * cos(theta))
        shots.append(CameraShot(f"frame_{i:04d}", pos, (11, 2.05, 11.1)))
    record(KYOTO, shots, output)


if __name__ == "__main__":
    for room in ROOMS:
        record_ranked(room)
    kyoto_orbit()
