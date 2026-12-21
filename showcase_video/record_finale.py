#!/usr/bin/env python3
"""Capture the Apple Cotai orbit and the conversation-pit walk."""

from __future__ import annotations

import json
from math import cos, sin, tau
from pathlib import Path
import subprocess
import time
import tempfile

from record_opener import RUNS
from record_timelapse import SHOWCASE_DIR, CameraShot, parse_sponge_schem_v2
from render_scene import WORLD_ORIGIN, SceneBounds, render_showcase_mode

APPLE = "popular_interiors_easy_apple_cotai_bamboo"
PIT = "mid_century_medium_conversation_pit"
ACTOR = "Builder"
FPS = 30
GAMEPLAY_CROP = "crop=iw-32:(iw-32)*9/16:16:ih-oh-16"
ORBIT_FRAMES = 180
WALK_FRAMES = 90


def orbit_shots() -> list[CameraShot]:
    shots = []
    for frame in range(ORBIT_FRAMES):
        angle = tau * frame / (ORBIT_FRAMES - 1)
        dx, dz = sin(angle), cos(angle)
        radius = 8.3 / (dx**8 + dz**8)**(1 / 8)
        position = (11 + radius * dx, 4.15, 11 + radius * dz)
        shots.append(CameraShot(f"frame_{frame:04d}", position, (11, 3.65, 11)))
    return shots


def walk_shots() -> list[CameraShot]:
    return [CameraShot(f"frame_{frame:04d}", (9, 4, 15), (9, 2, 10))
            for frame in range(WALK_FRAMES)]


def pit_pan_shots() -> list[CameraShot]:
    shots = []
    for frame in range(90):
        t = frame / 89
        ease = t * t * (3 - 2 * t)
        position = (10.25 - 1.5 * ease, 4.55 - 0.55 * ease, 13.1 - 2.35 * ease)
        shots.append(CameraShot(f"frame_{frame:04d}", position, (8.9, 1.6, 7.1)))
    return shots


def record(slug: str, shots: list[CameraShot], output: Path, *, walk: bool = False) -> None:
    run = RUNS / slug
    w, h, length, blocks = parse_sponge_schem_v2(run / "reconstruction.schem")
    entities_path = run / "entities.json"
    entities = json.loads(entities_path.read_text()) if entities_path.is_file() else []
    actor = None

    def launch_actor(port: int) -> None:
        nonlocal actor
        actor = subprocess.Popen(
            ["node", str(SHOWCASE_DIR / "builder_bot.mjs"), str(port), ACTOR, "--pose-only"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if actor.stdout.readline().strip() != "READY":
            raise RuntimeError("Conversation-pit actor failed to join")

    def follow_actor(rcon, shot: CameraShot) -> CameraShot:
        ox, oy, oz = WORLD_ORIGIN
        stop_z = 7.85
        frame = int(shot.name.removeprefix("frame_"))
        if frame == 0:
            rcon.command(f"gamemode survival {ACTOR}")
            rcon.command(f"tp {ACTOR} {ox+9.08} {oy+2} {oz+12.86} 180 0")
            rcon.command(f"attribute {ACTOR} minecraft:generic.movement_speed base set 0.045")
            time.sleep(0.4)

        actor.stdin.write(json.dumps({"cmd": "walk_frame", "advance": frame % 2 == 0, "stopZ": oz + stop_z}) + "\n")
        actor.stdin.flush()
        position = json.loads(actor.stdout.readline())
        x, y, z = (position[axis] - offset for axis, offset in zip("xyz", WORLD_ORIGIN, strict=True))
        if frame == WALK_FRAMES - 1 and not (7.2 <= z <= 8.3 and abs(y - 1.0) < 0.15):
            raise RuntimeError(f"Character missed the center of the pit: z={z:.2f}, feet={y:.2f}")
        camera = (x + 0.8, 4.18, z + 2.40)
        return CameraShot(shot.name, camera, (x - 0.1, y + 1.05, z - 0.85))

    print(f"Recording {slug} ({len(shots)} frames)", flush=True)
    with tempfile.TemporaryDirectory(prefix=".finale-", dir=SHOWCASE_DIR) as work:
        frames = Path(work)
        try:
            result = render_showcase_mode(
                blocks, SceneBounds(0, w - 1, 0, h - 1, 0, length - 1), shots, frames,
                width=1280, height=720, time_of_day=4500, settle_seconds=0.13,
                entities=entities, capture_window_sequence=True,
                before_client=launch_actor if walk else None,
                prepare_frame=follow_actor if walk else None,
            )
        finally:
            if actor and actor.poll() is None:
                actor.terminate()
                actor.wait(timeout=5)
        if len(result["captures"]) != len(shots) or not all(
            frame["captured"] for frame in result["captures"]
        ):
            raise RuntimeError(f"Incomplete capture: {slug}")
        staged = frames / output.name
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-framerate", str(FPS), "-i", str(frames / "frame_%04d.jpg"),
                "-vf", f"{GAMEPLAY_CROP},scale=1920:1080:flags=lanczos,setsar=1",
                "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(staged),
            ],
            check=True,
        )
        staged.replace(output)
    print(output, flush=True)


def main() -> None:
    record(APPLE, orbit_shots(), SHOWCASE_DIR / "apple_cotai_wall_orbit_6s.mp4")
    record(PIT, pit_pan_shots(), SHOWCASE_DIR / "conversation_pit_camera_glide_3s.mp4")


if __name__ == "__main__":
    main()
