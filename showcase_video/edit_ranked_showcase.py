#!/usr/bin/env python3
"""Assemble the public showcase with two intro orbits and an aisle walkthrough."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from record_ranked_builds import FOREST, RATTAN
from record_robot_build import APPLE, FPS, RUNS, SHOWCASE_DIR, TRACK

BUILD_CAPTURE_FRAMES = 201
FINISHED_HOLD_FRAMES = 2 * FPS
BUILD_FRAMES = BUILD_CAPTURE_FRAMES + FINISHED_HOLD_FRAMES
WALK_FRAMES = 96
TAG_FRAME = round(BUILD_FRAMES * 3 / 5)
APPLE_INTRO_FRAMES = 90
KYOTO_INTRO_FRAMES = 75
DURATION = (APPLE_INTRO_FRAMES + KYOTO_INTRO_FRAMES + BUILD_FRAMES * 3 + WALK_FRAMES) / FPS
MONO = "/System/Library/Fonts/SFNSMono.ttf"
BUILDS = (
    (APPLE, "apple_cotai_crt_robot_placement_4k.mp4",
     ("The layout and bamboo read clearly, but the ceiling",
      "and glazing lose key architectural details.")),
    (RATTAN, f"{RATTAN}_crt_build_4k.mp4",
     ("The layout and colors match, but thick window frames",
      "and blocky furniture lose the reference’s refinement.")),
    (FOREST, f"{FOREST}_crt_build_4k.mp4",
     ("The layout and lighting read clearly, but the furniture",
      "is too simplified to match the reference.")),
)


def draw_tag(path: Path, slug: str, lines: tuple[str, str]) -> None:
    result = json.loads((RUNS / slug / "rewards.json").read_text())["multimodal_judge"]
    score = result["unweighted_mean_1_to_10"]
    label = Image.new("RGBA", (2136, 232))
    draw = ImageDraw.Draw(label)
    draw.rounded_rectangle((0, 0, 2135, 231), radius=8, fill=(234, 240, 234, 229))
    ink = (42, 82, 55, 255)
    heading = ImageFont.truetype(MONO, 49)
    body = ImageFont.truetype(MONO, 43)
    draw.text((44, 24), "LLM judge", font=heading, fill=ink)
    draw.text((2092, 24), f"{score:.1f} / 10", font=heading, fill=ink, anchor="ra")
    for y, line in zip((105, 161), lines, strict=True):
        draw.text((44, y), line, font=body, fill=ink)
    label.save(path)


def main() -> None:
    output = SHOWCASE_DIR / "mine_reconstruct_public_showcase_4k.mp4"
    with tempfile.TemporaryDirectory(prefix=".ranked-edit-", dir=SHOWCASE_DIR) as work:
        work_dir = Path(work)
        args = [
            "ffmpeg", "-v", "error",
            "-i", str(SHOWCASE_DIR / "apple_cotai_wall_orbit_6s.mp4"),
            "-i", str(SHOWCASE_DIR / "kyoto_courtyard_turn_2p5s.mp4"),
            "-i", str(SHOWCASE_DIR / "apple_cotai_aisle_walkthrough_3p2s.mp4"),
        ]
        fit = "scale=3840:2160:flags=lanczos,setsar=1,format=yuv420p"
        filters = [
            f"[0:v]trim=end_frame=57,minterpolate=fps=50:mi_mode=mci:mc_mode=aobmc,"
            f"trim=end_frame={APPLE_INTRO_FRAMES},setpts=5*(PTS-STARTPTS)/3,"
            f"fps=30,{fit},fade=t=in:s=0:n=5[intro0]",
            f"[1:v]trim=end_frame={KYOTO_INTRO_FRAMES},setpts=PTS-STARTPTS,{fit},eq=gamma=1.26[intro1]",
            f"[2:v]trim=end_frame={WALK_FRAMES},setpts=PTS-STARTPTS,{fit},fade=t=out:s=75:n=20[walk]",
        ]
        for index, (slug, filename, comment) in enumerate(BUILDS):
            label = work_dir / f"tag_{index}.png"
            draw_tag(label, slug, comment)
            args.extend(["-i", str(SHOWCASE_DIR / filename),
                         "-loop", "1", "-framerate", "30", "-i", str(RUNS / slug / "reference.jpg"),
                         "-loop", "1", "-framerate", "30", "-i", str(label)])
            video = 3 + index * 3
            filters.extend([
                f"[{video}:v]trim=end_frame={BUILD_CAPTURE_FRAMES},setpts=PTS-STARTPTS,"
                f"tpad=stop={FINISHED_HOLD_FRAMES}:stop_mode=clone[base{index}]",
                f"[{video + 1}:v]trim=end_frame={BUILD_FRAMES},"
                "scale=1872:1054:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,"
                "pad=1872:1054:(ow-iw)/2:(oh-ih)/2:color=0x151515,setsar=1,format=yuv420p,"
                f"fade=t=in:s=0:n=5[ref{index}]",
                f"[{video + 2}:v]format=rgba,fade=t=in:s={TAG_FRAME}:n=9:alpha=1,"
                f"trim=end_frame={BUILD_FRAMES}[tag{index}]",
                f"[base{index}][ref{index}]overlay=24:552:shortest=1[paired{index}]",
                f"[paired{index}][tag{index}]overlay=852:1470:"
                f"enable='gte(n,{TAG_FRAME})':shortest=1[build{index}]",
            ])
        music = 3 + 3 * len(BUILDS)
        filters.extend([
            "[intro0][intro1][build0][build1][build2][walk]concat=n=6:v=1:a=0[out]",
            f"[{music}:a]afade=t=in:st=0:d=0.35,afade=t=out:st={DURATION - 0.7}:d=0.7[audio]",
        ])
        staged = work_dir / output.name
        args.extend([
            "-ss", "91", "-i", str(TRACK), "-filter_complex_threads", "4",
            "-filter_complex", ";".join(filters),
            "-map", "[out]", "-map", "[audio]", "-t", str(DURATION),
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(staged),
        ])
        subprocess.run(args, check=True)
        staged.replace(output)


if __name__ == "__main__":
    main()
