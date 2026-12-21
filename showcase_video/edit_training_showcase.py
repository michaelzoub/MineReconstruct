#!/usr/bin/env python3
"""Assemble the eval-to-post-training teaser with empty Qwen comparison slots."""

from pathlib import Path
import json
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

from edit_ranked_showcase import BUILD_CAPTURE_FRAMES
from record_robot_build import APPLE, FPS, RUNS, SHOWCASE_DIR, TRACK
from record_training_showcase import APPLE_TURN, EVAL_BUILD, KYOTO_HANDLE_FRAMES, KYOTO_TURN, TURN_FRAMES

SIZE = (3840, 2160)
TRANSITION_FRAMES = 96
COMPARISON_FRAMES = 195
FINISHED_HOLD_FRAMES = 120
BUILD_FRAMES = BUILD_CAPTURE_FRAMES + FINISHED_HOLD_FRAMES
SCORE_FRAME = BUILD_CAPTURE_FRAMES + 4
REASON_FRAME = SCORE_FRAME + 12
END_FRAMES = 84
DURATION = (2 * TURN_FRAMES + BUILD_FRAMES + TRANSITION_FRAMES + COMPARISON_FRAMES + END_FRAMES) / FPS
MATTE = "#151515"
ASSETS = Path(__file__).with_name("assets")
WHITE = "#f0f1f0"
MUTED = "#b3b5b3"


def geist(size, *, weight=400, mono=False):
    font = ImageFont.truetype(str(ASSETS / ("GeistMono.ttf" if mono else "Geist.ttf")), size)
    font.set_variation_by_axes([weight])
    return font


def line_icons(directory: Path):
    # AppKit rasterizes the original Lucide paths at the label resolution.
    swift = """
import AppKit
for path in CommandLine.arguments.dropFirst() {
    let url = URL(fileURLWithPath: path)
    guard let image = NSImage(contentsOf: url), let tiff = image.tiffRepresentation,
        let bitmap = NSBitmapImageRep(data: tiff), let png = bitmap.representation(using: .png, properties: [:])
        else { exit(1) }
    try png.write(to: url.deletingPathExtension().appendingPathExtension("png"))
}
"""
    sources = []
    for name in ("box", "scan-eye"):
        destination = directory / f"{name}.svg"
        svg = (ASSETS / destination.name).read_text()
        destination.write_text(svg.replace('width="24"', 'width="56"').replace(
            'height="24"', 'height="56"').replace('currentColor', MUTED).replace('stroke-width="2"', 'stroke-width="1.4"'))
        sources.append(destination)
    cache = Path(tempfile.gettempdir()) / "mine-reconstruct-swift-modules"
    subprocess.run(["swift", "-module-cache-path", str(cache), "-e", swift, *map(str, sources)], check=True)
    return {p.stem: Image.open(p.with_suffix(".png")).convert("RGBA") for p in sources}


def status(image, text, icon, x, y, *, right=False):
    draw = ImageDraw.Draw(image)
    font = geist(55, weight=500)
    if right:
        x -= round(draw.textlength(text, font=font)) + 76
    image.paste(icon, (x, y - 28), icon)
    draw.text((x + 76, y), text, font=font, fill=WHITE, anchor="lm")


def write_cards(directory: Path) -> None:
    icons = line_icons(directory)
    overlay = Image.new("RGBA", (SIZE[0], 490))
    status(overlay, "Kimi K3", icons["box"], 3712, 307, right=True)
    draw = ImageDraw.Draw(overlay)
    for x, label in ((128, "Reference"), (1944, "Reconstruction")):
        draw.text((x, 428), label, font=geist(52), fill=MUTED, anchor="lm")
    overlay.save(directory / "eval_title.png")

    judge = Image.new("RGBA", (SIZE[0], 330))
    draw = ImageDraw.Draw(judge)
    judge_icon = icons["scan-eye"].resize((38, 38), Image.Resampling.LANCZOS)
    judge_icon.putalpha(judge_icon.getchannel("A").point(lambda alpha: round(alpha * 0.67)))
    judge.alpha_composite(judge_icon, (128, 90))
    draw.text((180, 109), "LLM judge", font=geist(38), fill="#888b88", anchor="lm")
    score = json.loads((RUNS / APPLE / "rewards.json").read_text())["multimodal_judge"]["unweighted_mean_1_to_10"]
    score_font = geist(143, weight=500, mono=True)
    numeral_mask = Image.new("L", (360, 145))
    numeral_draw = ImageDraw.Draw(numeral_mask)
    cursor = 0
    for character in f"{score:.1f}":
        numeral_draw.text((cursor, 128), character, font=score_font, fill=255, anchor="ls")
        cursor += round(score_font.getlength(character)) - 5
    gradient = Image.new("RGBA", numeral_mask.size)
    gradient_draw = ImageDraw.Draw(gradient)
    for row in range(gradient.height):
        tone = round(249 - 63 * row / (gradient.height - 1))
        gradient_draw.line((0, row, gradient.width - 1, row), fill=(tone, tone, tone, 255))
    gradient.putalpha(numeral_mask)
    judge.alpha_composite(gradient, (128, 146))
    draw.text((128 + cursor + 11, 274), "/ 10", font=geist(60, mono=True), fill="#a7aaa7", anchor="ls")
    judge.save(directory / "judge.png")
    reasoning = Image.new("RGBA", judge.size)
    draw = ImageDraw.Draw(reasoning)
    draw.text((606, 231), "Strong layout and bamboo, with less faithful ceiling and glazing.",
              font=geist(61), fill=WHITE, anchor="lm")
    reasoning.save(directory / "reasoning.png")

    transition = Image.new("RGB", SIZE, MATTE)
    draw = ImageDraw.Draw(transition)
    for y, line in (
        (990, "I decided to post-train a tiny model"),
        (1150, "to see if it could build better interiors at lower cost."),
    ):
        draw.text((1920, y), line, anchor="mm", font=geist(126), fill=WHITE)
    transition.save(directory / "transition.png")

    placeholder = Image.new("RGBA", SIZE, MATTE)
    draw = ImageDraw.Draw(placeholder)
    for x, heading, icon in ((128, "Qwen Base", "box"), (1944, "Qwen Post-trained", "scan-eye")):
        status(placeholder, heading, icons[icon], x, 428)
        draw.rectangle((x, 490, x + 1767, 1483), fill="#1f211f", outline="#373a37", width=2)
    placeholder.save(directory / "placeholder.png")

    end = Image.new("RGB", SIZE, MATTE)
    ImageDraw.Draw(end).text((1920, 1080), "MineReconstruct", font=geist(196, weight=500),
                             fill=WHITE, anchor="mm")
    end.save(directory / "end.png")


def main() -> None:
    master = SHOWCASE_DIR / "mine_reconstruct_eval_to_post_training_4k.mp4"
    share = SHOWCASE_DIR / "mine_reconstruct_eval_to_post_training_under_20mb.mp4"
    with tempfile.TemporaryDirectory(prefix=".training-edit-", dir=SHOWCASE_DIR) as work:
        directory = Path(work)
        write_cards(directory)
        command = ["ffmpeg", "-v", "error"]
        for video in (APPLE_TURN, KYOTO_TURN, EVAL_BUILD):
            command.extend(["-i", str(video)])
        for name in ("eval_title", "judge", "reasoning", "transition", "placeholder", "end"):
            command.extend(["-loop", "1", "-framerate", str(FPS), "-i", str(directory / f"{name}.png")])
        fit = "scale=3840:2160:flags=lanczos,setsar=1,format=yuv420p"
        filters = [
            f"[0:v]trim=end_frame={TURN_FRAMES},setpts=PTS-STARTPTS,{fit},fade=t=in:s=0:n=5[apple]",
            f"[1:v]trim=start_frame={KYOTO_HANDLE_FRAMES}:end_frame={KYOTO_HANDLE_FRAMES + TURN_FRAMES},"
            f"setpts=PTS-STARTPTS,{fit},eq=gamma=1.26[kyoto]",
            f"[2:v]trim=end_frame={BUILD_CAPTURE_FRAMES},setpts=PTS-STARTPTS,"
            f"tpad=stop={FINISHED_HOLD_FRAMES}:stop_mode=clone,split=2[left_source][right_source]",
            "[left_source]crop=1872:1054:24:552,scale=1768:994:flags=lanczos,setsar=1[left]",
            "[right_source]crop=1872:1054:1944:552,scale=1768:994:flags=lanczos,setsar=1[right]",
            "[left][right]xstack=inputs=2:layout=0_0|1816_0:fill=0x151515[panels]",
            "[panels]pad=3840:2160:128:490:color=0x151515[build]",
            f"[3:v]format=rgba,trim=end_frame={BUILD_FRAMES},fade=t=in:s=0:n=5:alpha=1[title]",
            "[build][title]overlay=0:0:shortest=1[titled]",
            f"[4:v]format=rgba,trim=end_frame={BUILD_FRAMES},fade=t=in:s={SCORE_FRAME}:n=9:alpha=1[judge]",
            f"[5:v]format=rgba,trim=end_frame={BUILD_FRAMES},fade=t=in:s={REASON_FRAME}:n=10:alpha=1[reason]",
            "[titled][judge]overlay=0:1575:shortest=1[scored]",
            "[scored][reason]overlay=0:1575:shortest=1[eval]",
            f"[6:v]trim=end_frame={TRANSITION_FRAMES},setsar=1,format=yuv420p[transition]",
            f"[7:v]trim=end_frame={COMPARISON_FRAMES},setsar=1,format=yuv420p,"
            f"fade=t=out:s={COMPARISON_FRAMES - 18}:n=17[placeholder]",
            f"[8:v]trim=end_frame={END_FRAMES},setsar=1,format=yuv420p,"
            f"fade=t=in:s=0:n=20,fade=t=out:s={END_FRAMES - 22}:n=21[end]",
            "[apple][kyoto][eval][transition][placeholder][end]concat=n=6:v=1:a=0[out]",
            f"[9:a]afade=t=in:st=0:d=0.35,afade=t=out:st={DURATION - 0.7:.3f}:d=0.7[audio]",
        ]
        draft = directory / master.name
        command.extend([
            "-ss", "91", "-i", str(TRACK), "-filter_complex_threads", "4",
            "-filter_complex", ";".join(filters), "-map", "[out]", "-map", "[audio]",
            "-t", str(DURATION), "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(draft),
        ])
        subprocess.run(command, check=True)
        small = directory / share.name
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(draft), "-vf", "scale=1920:1080:flags=lanczos",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-maxrate", "4600k",
            "-bufsize", "4600k", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-t", str(DURATION), "-movflags", "+faststart", str(small),
        ], check=True)
        if small.stat().st_size >= 20_000_000:
            raise ValueError("Share export exceeds 20 MB")
        draft.replace(master)
        small.replace(share)


if __name__ == "__main__":
    main()
