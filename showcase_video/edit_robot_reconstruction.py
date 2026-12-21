#!/usr/bin/env python3
"""Edit the Apple Cotai capture as a side-by-side reconstruction sequence."""

from __future__ import annotations

import json
from math import sin
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from record_robot_build import APPLE, BUILD_FRAMES, FPS, INTRO_FRAMES, PHASE_FRAMES, RUNS, TRACK, material_batches
from record_timelapse import SHOWCASE_DIR, parse_sponge_schem_v2

WIDTH, HEIGHT = 1920, 1080
DURATION = 9
BUILD_RATE = 0.87
MONO = "/System/Library/Fonts/SFNSMono.ttf"
SANS = "/System/Library/Fonts/HelveticaNeue.ttc"
SAGE = (218, 237, 222)
INK = (42, 82, 55)
CYAN = (136, 227, 226)
VIEW = (972, 276, 1907, 802)
STAGES = ("Quartz floor", "Wood furniture", "Glass perimeter", "Bamboo grove", "Ceiling and lights")
# The first stage includes the close-up followed by the rest of the floor.
STAGE_LENGTHS = (INTRO_FRAMES + PHASE_FRAMES[0], *PHASE_FRAMES[1:])


def draw_overlay(frame, cumulative, score):
    seconds = frame / FPS
    source_frame = min(int(frame * BUILD_RATE), len(cumulative))
    done = source_frame >= BUILD_FRAMES
    remaining = source_frame
    for stage, length in enumerate(STAGE_LENGTHS):
        if remaining < length:
            break
        remaining -= length
    image = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = VIEW
    draw.text((24, 230), "Reference", font=FONTS["small"], fill=SAGE)
    draw.text((x0, 230), "MineReconstruct agent", font=FONTS["small"], fill=SAGE)
    draw.text((24, 185), "Apple Cotai Central", font=FONTS["title"], fill=(242, 246, 244))
    label = "Build complete" if done else STAGES[stage]
    count = cumulative[source_frame - 1] if source_frame else 0
    draw.text((x0, 185), label, font=FONTS["title"], fill=CYAN if not done else SAGE)
    draw.text((x1, 234), f"{count:,} / {cumulative[-1]:,} blocks", anchor="ra", font=FONTS["small"], fill=SAGE)

    bar_width = 936
    total = sum(STAGE_LENGTHS)
    start = 0
    for i, (name, length) in enumerate(zip(STAGES, STAGE_LENGTHS, strict=True)):
        left = x0 + round(start * bar_width / total)
        end = start + length
        right = x0 + round(end * bar_width / total) - 5
        draw.rectangle((left, 821, right, 823), fill=(68, 83, 83, 255))
        filled = min(right, x0 + round(source_frame * bar_width / total))
        if filled > left:
            draw.rectangle((left, 821, filled, 823), fill=(*CYAN, 255))
        start = end

    if not done:
        # A short sweep at each material boundary marks the next reconstruction pass.
        position = remaining / STAGE_LENGTHS[stage]
        if position < 0.55:
            sweep = position / 0.55
            y = y0 + int((y1 - y0 - 1) * sweep)
            intensity = sin(sweep * 3.14159265) ** 0.55
            for offset in range(19, 0, -1):
                row = y - offset
                if row >= y0:
                    strength = round(62 * intensity * (1 - offset / 20) ** 2)
                    draw.line((x0, row, x1, row), fill=(*CYAN, strength))
            draw.line((x0, y, x1, y), fill=(*CYAN, round(190 * intensity)), width=2)
            for offset in range(72, 936, 72):
                draw.line((x0 + offset, y0, x0 + offset, y1), fill=(*CYAN, round(26 * intensity)))
            for row in range(y0 + 62, y1, 62):
                draw.line((x0, row, x1, row), fill=(*CYAN, round(26 * intensity)))
        for x, direction in ((x0, 1), (x1, -1)):
            for y, vertical in ((y0, 1), (y1, -1)):
                draw.line((x, y, x + 23 * direction, y), fill=(*CYAN, 195), width=2)
                draw.line((x, y, x, y + 23 * vertical), fill=(*CYAN, 195), width=2)

    if seconds >= 5.4:
        opacity = min(1, (seconds - 5.4) / 0.25)
        draw.rounded_rectangle((24, 854, 1160, 935), radius=4, fill=(234, 240, 234, round(229 * opacity)))
        draw.text((44, 868), f"LLM judge / Gemma 4 · {score:.1f} / 10", font=FONTS["tag"], fill=(*INK, round(255 * opacity)))
        draw.text((44, 904), "Strong layout and central bamboo. Ceiling, glass, and furniture miss key details.",
                  font=FONTS["note"], fill=(*INK, round(255 * opacity)))
    return image


FONTS = {
    "title": ImageFont.truetype(SANS, 30),
    "small": ImageFont.truetype(MONO, 17),
    "tag": ImageFont.truetype(MONO, 23),
    "note": ImageFont.truetype(MONO, 19),
}


def main():
    run = RUNS / APPLE
    _, _, _, blocks = parse_sponge_schem_v2(run / "reconstruction.schem")
    cumulative = []
    for batch in material_batches(blocks):
        cumulative.append((cumulative[-1] if cumulative else 0) + len(batch))
    score = json.loads((run / "rewards.json").read_text())["multimodal_judge"]["unweighted_mean_1_to_10"]
    output = SHOWCASE_DIR / "apple_cotai_agent_reconstruction_4k.mp4"
    with tempfile.TemporaryDirectory(prefix=".agent-edit-", dir=SHOWCASE_DIR) as work:
        staged = Path(work) / output.name
        command = [
            "ffmpeg", "-v", "error", "-i", str(SHOWCASE_DIR / "apple_cotai_robot_reference_short_tour.mp4"),
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
            "-ss", "85", "-i", str(TRACK), "-filter_complex_threads", "3",
            "-filter_complex",
            f"[0:v]trim=end_frame=210,setpts=(PTS-STARTPTS)/{BUILD_RATE},fps=30,"
            "tpad=stop=40:stop_mode=clone,trim=end_frame=270[base];"
            "[1:v]scale=3840:2160:flags=lanczos[graphics];"
            "[base][graphics]overlay=shortest=1,fade=t=out:s=253:n=16[out];"
            "[2:a]afade=t=in:st=0:d=0.35,afade=t=out:st=8.4:d=0.6[music]",
            "-map", "[out]", "-map", "[music]", "-t", str(DURATION),
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(staged),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
            for frame in range(DURATION * FPS):
                ffmpeg.stdin.write(draw_overlay(frame, cumulative, score).tobytes())
            ffmpeg.stdin.close()
            if ffmpeg.wait():
                raise subprocess.CalledProcessError(ffmpeg.returncode, command)
        staged.replace(output)


if __name__ == "__main__":
    main()
