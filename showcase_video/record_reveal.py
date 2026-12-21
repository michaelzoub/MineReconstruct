#!/usr/bin/env python3
"""Render the Bauhaus reference match and interior tour as a separate MP4."""

from __future__ import annotations

from itertools import pairwise
from math import cos, radians, sin
from pathlib import Path
import json
import subprocess
import tempfile

from record_timelapse import (
    FPS,
    SHOWCASE_DIR,
    WIDTH,
    HEIGHT,
    CameraShot,
    parse_sponge_schem_v2,
)
from render_scene import SceneBounds, render_showcase_mode

REFERENCE_FRAMES = 42
REVEAL_HOLD_FRAMES = 18
TOUR_FRAMES = 180
PLAYBACK_SPEED = 1.25
SOURCE_FPS = int(FPS / PLAYBACK_SPEED)
OUTPUT_WIDTH = 2560
OUTPUT_HEIGHT = 1440
MATCH_POS = (9.5, 2.62, 15.5)
MATCH_TARGET = (9.5, 2.4, 1.0)
# Seconds into the tour, eye x/z, heading relative to north, and down tilt.
TOUR_KEYS = (
    (0.0, 9.5, 15.5, 0.0, 0.87),
    (1.9, 8.6, 12.7, -48.0, 9.0),
    (3.9, 11.8, 10.8, 16.0, 1.0),
    (6.0, 16.1, 10.6, -27.0, -4.0),
)


def track(seconds: float, channel: int) -> float:
    """Interpolate a camera channel with continuous speed and still endpoints."""
    for i, (start, end) in enumerate(pairwise(TOUR_KEYS)):
        if seconds <= end[0]:
            break
    span = end[0] - start[0]
    t = (seconds - start[0]) / span
    previous = TOUR_KEYS[i - 1] if i else start
    following = TOUR_KEYS[i + 2] if i + 2 < len(TOUR_KEYS) else end
    outgoing = (end[channel] - previous[channel]) / (end[0] - previous[0]) if i else 0
    incoming = (following[channel] - start[channel]) / (following[0] - start[0]) if following != end else 0
    return (
        (2 * t**3 - 3 * t**2 + 1) * start[channel]
        + (t**3 - 2 * t**2 + t) * span * outgoing
        + (-2 * t**3 + 3 * t**2) * end[channel]
        + (t**3 - t**2) * span * incoming
    )


def tour_shots() -> list[CameraShot]:
    shots = [CameraShot("frame_0000", MATCH_POS, MATCH_TARGET)]
    for frame in range(1, TOUR_FRAMES + 1):
        seconds = TOUR_KEYS[-1][0] * frame / TOUR_FRAMES
        x, z, heading, tilt = (track(seconds, channel) for channel in range(1, 5))
        yaw, pitch = radians(heading), radians(tilt)
        y = MATCH_POS[1]
        target = (x + sin(yaw) * cos(pitch), y - sin(pitch), z - cos(yaw) * cos(pitch))
        shots.append(CameraShot(f"frame_{frame:04d}", (x, y, z), target))
    return shots


def reference_move(fps: int) -> str:
    # Pull back from the pendants to the centered match frame. Supersampling
    # keeps zoompan's integer crop coordinates from producing visible steps.
    progress = f"on/{REFERENCE_FRAMES - 1}"
    remaining = f"(1-({progress})*({progress})*(3-2*({progress})))"
    return (
        f"scale={2 * OUTPUT_WIDTH}:{2 * OUTPUT_HEIGHT}:force_original_aspect_ratio=increase:"
        f"force_divisible_by=2:flags=lanczos,crop={2 * OUTPUT_WIDTH}:{2 * OUTPUT_HEIGHT},"
        f"zoompan=z='1+0.23*{remaining}':x='(iw-iw/zoom)*0.82':"
        f"y='(ih-ih/zoom)*0.36':d={REFERENCE_FRAMES}:"
        f"s={OUTPUT_WIDTH}x{OUTPUT_HEIGHT}:fps={fps},setsar=1"
    )


def encode(frames: Path, reference: Path, output: Path) -> None:
    # Center-crop the taller reference to match the widescreen construction clip.
    size = (
        f"scale={OUTPUT_WIDTH}:{OUTPUT_HEIGHT}:force_original_aspect_ratio=increase:"
        f"force_divisible_by=2:flags=lanczos,crop={OUTPUT_WIDTH}:{OUTPUT_HEIGHT},setsar=1"
    )
    edits = (
        f"[0:v]{reference_move(SOURCE_FPS)},setpts=PTS-STARTPTS[reference];"
        f"[1:v]crop=iw:iw*9/16:0:ih-oh,{size},tpad=start={REVEAL_HOLD_FRAMES - 1}:start_mode=clone,"
        "setpts=PTS-STARTPTS[rebuild];[reference][rebuild]concat=n=2:v=1:a=0[edit];"
        f"[edit]setpts=PTS/{PLAYBACK_SPEED}[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(reference),
            "-framerate", str(SOURCE_FPS), "-i", str(frames / "frame_%04d.jpg"),
            "-filter_complex", edits, "-map", "[out]", "-r", str(FPS),
            "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )


def main() -> None:
    scene = SHOWCASE_DIR / "scene"
    width, height, length, blocks = parse_sponge_schem_v2(scene / "reconstruction.schem")
    bounds = SceneBounds(0, width - 1, 0, height - 1, 0, length - 1)
    entities = json.loads((scene / "entities.json").read_text(encoding="utf-8"))
    shots = tour_shots()
    output = SHOWCASE_DIR / "bauhaus_reveal_8s_dynamic.mp4"

    with tempfile.TemporaryDirectory(prefix=".reveal-", dir=SHOWCASE_DIR) as work:
        frames = Path(work)
        print(f"Capturing {len(shots)} Minecraft frames...", flush=True)
        result = render_showcase_mode(
            blocks, bounds, shots, frames, width=WIDTH, height=HEIGHT,
            time_of_day=4500, settle_seconds=0.12, entities=entities,
            capture_window_sequence=True,
        )
        for shot, capture in zip(shots, result["captures"], strict=True):
            if not capture["captured"]:
                raise RuntimeError(f"Window capture failed for {shot.name}: {capture}")
        print("Encoding reference, reveal, and interior tour...", flush=True)
        staged = frames / output.name
        encode(frames, scene / "reference.jpg", staged)
        staged.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
