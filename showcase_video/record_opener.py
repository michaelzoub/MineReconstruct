#!/usr/bin/env python3
"""Build the three-run side-by-side showcase opener."""

from __future__ import annotations

import json
from math import cos, radians, sin
from pathlib import Path
import subprocess
import tempfile

from record_timelapse import REPO_ROOT, SHOWCASE_DIR, CameraShot, parse_sponge_schem_v2
from render_scene import SceneBounds, render_showcase_mode

RUNS = REPO_ROOT / "bench/eval_runs/prime_full33_v015/moonshotai__kimi-k3"
BAUHAUS = "bauhaus_easy_concrete_beam_dining"
JAPANESE = "japanese_hard_courtyard_interior"
RATTAN = "contemporary_easy_rattan_garden_study"
FPS = 30
SHOT_SECONDS = 4
SHOT_FRAMES = FPS * SHOT_SECONDS

# Cubic camera routes. Each control point contains eye x/z, heading east
# of north, and downward tilt. Y stays at the run's reference eye height.
ROUTES = {
    JAPANESE: (
        (10.5, 19.5, 0, 0.68),
        (11.5, 17.8, -27, 8),
        (13.9, 16.8, 2, 2),
        (16.3, 15.9, 24, 2),
    ),
    RATTAN: (
        (7.5, 11.5, 0, 1.2),
        (6.6, 11.0, -38, 8),
        (4.7, 9.0, 5, 4),
        (5.5, 6.7, 63, 3),
    ),
}


def capture_tour(slug: str, directory: Path) -> None:
    run = RUNS / slug
    w, h, length, blocks = parse_sponge_schem_v2(run / "reconstruction.schem")
    shots = []
    for frame in range(SHOT_FRAMES):
        t = frame / (SHOT_FRAMES - 1)
        weights = ((1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t**3)
        x, z, heading, tilt = (
            sum(weight * value for weight, value in zip(weights, axis, strict=True))
            for axis in zip(*ROUTES[slug], strict=True)
        )
        y = 2.62
        yaw, pitch = radians(heading), radians(tilt)
        target = (x + sin(yaw) * cos(pitch), y - sin(pitch), z - cos(yaw) * cos(pitch))
        shots.append(CameraShot(f"frame_{frame:04d}", (x, y, z), target))

    print(f"Capturing {slug}", flush=True)
    entities_path = run / "entities.json"
    entities = json.loads(entities_path.read_text()) if entities_path.is_file() else []
    result = render_showcase_mode(
        blocks, SceneBounds(0, w - 1, 0, h - 1, 0, length - 1), shots, directory,
        width=1024, height=768, time_of_day=4500, settle_seconds=0.12,
        entities=entities,
        capture_window_sequence=True,
    )
    if len(result["captures"]) != len(shots) or not all(
        capture["captured"] for capture in result["captures"]
    ):
        raise RuntimeError(f"Incomplete capture for {slug}")


def make_pair(slug: str, video_input: list[str], motion: str, output: Path) -> None:
    # Use identical 4:3 panels centered inside a 16:9 frame.
    panel = (
        "scale=936:702:force_original_aspect_ratio=increase:"
        "force_divisible_by=2:flags=lanczos,crop=936:702,setsar=1,format=yuv420p"
    )
    filters = (
        f"[0:v]{panel}[reference];[1:v]{motion},{panel}[tour];"
        "[reference][tour]xstack=inputs=2:layout=12_0|960_0:fill=0x151515[side];"
        "[side]pad=1920:1080:0:189:color=0x151515[out]"
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-loop", "1", "-framerate", str(FPS), "-i", str(RUNS / slug / "reference.jpg"),
            *video_input, "-filter_complex", filters, "-map", "[out]",
            "-frames:v", str(SHOT_FRAMES), "-r", str(FPS),
            "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(output),
        ],
        check=True,
    )


def main() -> None:
    output = SHOWCASE_DIR / "interior_comparison_opener_12s.mp4"
    with tempfile.TemporaryDirectory(prefix=".opener-", dir=SHOWCASE_DIR) as work:
        directory = Path(work)
        make_pair(
            BAUHAUS,
            ["-i", str(SHOWCASE_DIR / "bauhaus_reveal_8s.mp4")],
            "trim=start_frame=60,setpts=(PTS-STARTPTS)*2/3,fps=30:eof_action=pass",
            directory / "01.mp4",
        )
        for number, slug in enumerate(ROUTES, start=2):
            frames = directory / slug
            capture_tour(slug, frames)
            motion = "crop=iw:iw*3/4:0:ih-oh,setpts=PTS-STARTPTS"
            if slug == JAPANESE:
                # Lift the courtyard shadows while preserving its lantern light.
                motion += ",eq=gamma=1.35"
            make_pair(
                slug, ["-framerate", "30", "-i", str(frames / "frame_%04d.jpg")],
                motion, directory / f"{number:02d}.mp4",
            )
        playlist = directory / "clips.txt"
        playlist.write_text("file '02.mp4'\nfile '03.mp4'\nfile '01.mp4'\n")
        staged = directory / output.name
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                "-i", str(playlist), "-c", "copy", "-movflags", "+faststart", str(staged),
            ],
            check=True,
        )
        staged.replace(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
