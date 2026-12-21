#!/usr/bin/env python3
"""Record the Apple Cotai build with in-world placement previews."""

from __future__ import annotations

from io import BytesIO
import json
from itertools import product
from math import atan2, cos, degrees, hypot, tau
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image, ImageDraw

from record_finale import APPLE, GAMEPLAY_CROP, RUNS
from record_timelapse import BUILDER_NAME, SHOWCASE_DIR, CameraShot, parse_sponge_schem_v2
from render_scene import DEFAULT_RUNTIME_DIR, WORLD_ORIGIN, SceneBounds, render_showcase_mode, to_rcon_commands

FPS = 30
BUILD_FRAMES = 189
REVEAL_FRAMES = 30
PACK_NAME = "apple_robot_crt_projection.zip"
PREVIEW_LEAD = 7
INTRO_FRAMES = 24
PHASE_FRAMES = (22, 40, 33, 35, 35)
HIGHLIGHT_FRAMES = 5
CLOSE_TILES = [(x, 0, z) for z in (18, 17) for x in (10, 11, 12, 13)]
TRACK = Path.home() / "Downloads/Skee Mask - ITLP19 - Resort/Skee Mask - ITLP19 - Resort - 03 Reminiscrmx.flac"


def png(image: Image.Image) -> bytes:
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def robot_skin(arm_width: int) -> Image.Image:
    skin = Image.new("RGBA", (64, 64))
    pen = ImageDraw.Draw(skin)
    shell = "#b5b3a0"
    edge = "#817e6d"
    dark = "#464641"
    inset = "#969482"
    green = "#71a756"

    def box(u: int, v: int, w: int, h: int, depth: int) -> None:
        pen.rectangle((u + depth, v, u + 2 * depth + 2 * w - 1 - depth, v + depth - 1), fill=edge)
        pen.rectangle((u, v + depth, u + 2 * depth + 2 * w - 1, v + depth + h - 1), fill=edge)
        for x in (u + depth, u + 2 * depth + w):
            pen.rectangle((x, v + depth, x + w - 1, v + depth + h - 1), fill=shell)
            pen.line((x, v + depth + h - 1, x + w - 1, v + depth + h - 1), fill=dark)

    box(0, 0, 8, 8, 8)
    box(16, 16, 8, 12, 4)
    for u, v, w in [(0, 16, 4), (16, 48, 4), (40, 16, arm_width), (32, 48, arm_width)]:
        box(u, v, w, 12, 4)
        for x in (u + 4, u + 8 + w):
            pen.rectangle((x, v + 8, x + w - 1, v + 10), fill=dark)
            pen.line((x, v + 13, x + w - 1, v + 13), fill=inset)
            if w >= 3:
                pen.point((x + 1, v + 9), fill="#b26d63")
                pen.point((x + 2, v + 9), fill="#54768d")
    # Beige monitor bezel, black CRT display, and two white cursor-like eyes.
    pen.rectangle((8, 8, 15, 15), fill=shell)
    pen.rectangle((9, 9, 14, 14), fill="#10110e")
    pen.line((9, 9, 14, 9), fill=dark)
    pen.line((10, 11, 10, 12), fill="#f3f4ea")
    pen.line((13, 11, 13, 12), fill="#f3f4ea")
    pen.line((1, 12, 3, 12), fill=dark)
    pen.line((1, 13, 3, 13), fill=inset)
    pen.rectangle((21, 21, 26, 28), outline=edge, fill="#c4c0a9")
    pen.rectangle((23, 23, 24, 25), fill=green)
    pen.line((20, 29, 27, 29), fill=dark)
    pen.point((22, 29), fill="#b26d63")
    pen.point((24, 29), fill="#54768d")
    return skin


def write_pack(destination: Path) -> None:
    size, count = 16, 24
    texture = Image.new("RGBA", (size, size * count))
    for frame in range(count):
        for y in range(size):
            for x in range(size):
                shimmer = (0.5 + 0.5 * cos(tau * (x / size - y / size - frame / count))) ** 3
                texture.putpixel((x, frame * size + y),
                                 (int(45 + 166 * shimmer), int(172 + 80 * shimmer), 255, 218))

    elements = []
    for length_axis in range(3):
        short_axes = [axis for axis in range(3) if axis != length_axis]
        for sides in product((0, 1), repeat=2):
            low, high = [0, 0, 0], [16, 16, 16]
            for axis, side in zip(short_axes, sides, strict=True):
                low[axis] = 15.3 * side
                high[axis] = low[axis] + 0.7
            elements.append({
                "from": low, "to": high, "shade": False,
                "faces": {direction: {"texture": "#line", "uv": [0, 0, 16, 16]}
                          for direction in ("north", "south", "east", "west", "up", "down")},
            })
    with ZipFile(destination, "w", ZIP_DEFLATED) as pack:
        root = "assets/minecraft/"
        block = root + "textures/block/robot_projection.png"
        model = {"ambientocclusion": False, "textures": {"line": "minecraft:block/robot_projection",
                 "particle": "minecraft:block/robot_projection"}, "elements": elements}
        pack.writestr("pack.mcmeta", json.dumps({"pack": {"pack_format": 22, "description": "Robot skin and in-world cyan placement previews"}}))
        pack.writestr(root + "models/block/robot_projection.json", json.dumps(model))
        pack.writestr(root + "blockstates/magenta_stained_glass.json",
                      json.dumps({"variants": {"": {"model": "minecraft:block/robot_projection"}}}))
        pack.writestr(block, png(texture))
        pack.writestr(block + ".mcmeta", json.dumps({"animation": {"frametime": 2, "interpolate": True}}))
        for variant, width in (("wide", 4), ("slim", 3)):
            skin = png(robot_skin(width))
            for name in ("makena", "noor", "alex", "efe", "steve", "zuri", "sunny", "kai", "ari"):
                pack.writestr(f"assets/minecraft/textures/entity/player/{variant}/{name}.png", skin)


def material_batches(blocks, *, close_tiles=CLOSE_TILES, width=22, length=22, roof_y=8):
    phases = [[] for _ in PHASE_FRAMES]
    for position, state in blocks.items():
        x, y, z = position
        if position in close_tiles:
            continue
        if y == 0:
            phase = 0
        elif y >= roof_y or (y >= roof_y - 3 and 1 < x < width - 2 and 1 < z < length - 2
                              and not state.startswith("minecraft:bamboo")):
            phase = 4
        elif state.startswith(("minecraft:bamboo", "minecraft:quartz_slab")):
            phase = 3
        elif x in (0, 1, width - 2, width - 1) or z in (0, 1, length - 2, length - 1):
            phase = 2
        else:
            phase = 1
        phases[phase].append(position)

    batches = [[close_tiles[i // 3]] if i % 3 == 0 else [] for i in range(INTRO_FRAMES)]
    for phase, frames in zip(phases, PHASE_FRAMES, strict=True):
        # Bottom-up for support-dependent blocks, with an alternating row sweep.
        phase.sort(key=lambda pos: (pos[1], -pos[2], pos[0] if pos[2] % 2 else -pos[0]))
        for frame in range(frames):
            start = round(frame * len(phase) / frames)
            end = round((frame + 1) * len(phase) / frames)
            batches.append(phase[start:end])
    return batches


def placement_box(state):
    """Local origin and dimensions of the native guide for common block shapes."""
    if "_slab[" in state and "type=double" not in state:
        return (0, 0.5 if "type=top" in state else 0, 0), (1, 0.5, 1)
    if state.startswith("minecraft:bamboo"):
        return (0.35, 0, 0.35), (0.30, 1, 0.30)
    if "pressure_plate" in state:
        return (0.0625, 0, 0.0625), (0.875, 0.1, 0.875)
    if "end_rod" in state and ("facing=up" in state or "facing=down" in state):
        return (0.375, 0, 0.375), (0.25, 1, 0.25)
    return (0, 0, 0), (1, 1, 1)


def position_at(position, offsets):
    return tuple(origin + coordinate + offset
                 for origin, coordinate, offset in zip(WORLD_ORIGIN, position, offsets, strict=True))


def summon_preview(rcon, position, state, placement_frame):
    offset, size = placement_box(state)
    x, y, z = position_at(position, offset)
    dimensions = ",".join(f"{side:.4f}f" for side in size)
    rcon.command(
        f"summon minecraft:block_display {x:.4f} {y:.4f} {z:.4f} "
        f'{{block_state:{{Name:"minecraft:magenta_stained_glass"}},'
        f'Tags:["preview_{placement_frame}"],brightness:{{block:15,sky:15}},'
        'transformation:{translation:[0f,0f,0f],left_rotation:[0f,0f,0f,1f],'
        f'scale:[{dimensions}],right_rotation:[0f,0f,0f,1f]}}}}'
    )


def emit_glint(rcon, position, state, amount, after):
    offset, size = placement_box(state)
    px, py, pz = position_at(position, (
        offset[0] + size[0] * (0.18 + 0.64 * amount),
        offset[1] + size[1] + 0.045 + (0.2 * amount if after else 0),
        offset[2] + size[2] * 0.5,
    ))
    scale = 0.8 - 0.43 * amount if after else 0.55 + 0.28 * amount
    color = "0.68 0.97 1" if after else "0.24 0.84 1"
    spread = size[2] * 0.24
    rcon.command(
        f"particle dust {color} {scale:.2f} {px:.3f} {py:.3f} {pz:.3f} "
        f"0.025 0.018 {spread:.3f} 0 5 force ShowcaseCam"
    )


def camera(frame):
    if frame < INTRO_FRAMES:
        t = frame / INTRO_FRAMES
        eye = (11.1 + 0.65 * t, 3.15 + 0.25 * t, 19.65)
        target = (11.4, 1.45, 17.6)
    else:
        t = min((frame - INTRO_FRAMES) / (BUILD_FRAMES - INTRO_FRAMES), 1)
        ease = t * t * (3 - 2 * t)
        eye = (6.55 + 3.95 * ease, 4.5 - 1.1 * ease, 18.65 - 0.65 * ease)
        target = (11, 2.1 + 1.0 * ease, 10.85)
    return CameraShot(f"frame_{frame:04d}", eye, target)


def record_build(pack_path: Path, output: Path, *, slug: str = APPLE, opening_tiles=CLOSE_TILES,
                 camera_for_frame=camera, roof_y: int = 8) -> None:
    run = RUNS / slug
    w, h, length, blocks = parse_sponge_schem_v2(run / "reconstruction.schem")
    bounds = SceneBounds(0, w - 1, 0, h - 1, 0, length - 1)
    if any(position not in blocks for position in opening_tiles):
        raise ValueError(f"Opening floor tile missing in {slug}")
    batches = material_batches(blocks, close_tiles=opening_tiles, width=w, length=length, roof_y=roof_y)
    if len(batches) != BUILD_FRAMES:
        raise ValueError("Construction timing does not match the material batches")
    final_commands = to_rcon_commands(blocks, bounds)[1:]
    ox, oy, oz = WORLD_ORIGIN
    bot = None
    first_x, _, first_z = opening_tiles[0]
    actor = (first_x + 0.1, 1.03, first_z - 0.85)
    work = actor
    aim = (first_x + 0.5, 0.9, first_z + 0.5)
    # One placement plan drives the guides, robot aim, and pre/post sparkle.
    marked = {
        frame: sorted(batch, key=lambda pos: (abs(pos[0] - w / 2), -pos[2]))[:2]
        for frame, batch in enumerate(batches)
        if batch and (frame < INTRO_FRAMES or frame % 4 == 0)
    }
    marked_frames = sorted(marked)

    def launch_bot(port):
        nonlocal bot
        bot = subprocess.Popen(
            ["node", str(SHOWCASE_DIR / "builder_bot.mjs"), str(port), BUILDER_NAME, "--pose-only"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if bot.stdout.readline().strip() != "READY":
            raise RuntimeError("Robot builder failed to join")

    def build_frame(rcon, shot):
        nonlocal actor, work, aim
        frame = int(shot.name.rsplit("_", 1)[1])
        if frame == 0:
            rcon.command(f"gamemode creative {BUILDER_NAME}")
            rcon.command("gamerule randomTickSpeed 0")
        if frame == BUILD_FRAMES + HIGHLIGHT_FRAMES:
            for command in final_commands:
                rcon.command(command)
            rcon.command(f"gamemode spectator {BUILDER_NAME}")
            time.sleep(0.6)
        if frame < BUILD_FRAMES:
            for placement_frame in range(frame, frame + PREVIEW_LEAD + 1):
                if max(0, placement_frame - PREVIEW_LEAD) == frame:
                    for position in marked.get(placement_frame, []):
                        if placement_frame > frame:
                            summon_preview(rcon, position, blocks[position], placement_frame)
            if frame in marked and frame:
                rcon.command(f"kill @e[type=block_display,tag=preview_{frame}]")
            for x, y, z in batches[frame]:
                rcon.command(f"setblock {ox+x} {oy+y} {oz+z} {blocks[x,y,z]}")

            next_frame = next((key for key in marked_frames if key >= frame), None)
            if next_frame is not None and next_frame - frame <= PREVIEW_LEAD:
                position = marked[next_frame][0]
                bx, by, bz = position
                state = blocks[position]
                offset, size = placement_box(state)
                aim = tuple(v + o + extent / 2 for v, o, extent in zip(position, offset, size, strict=True))
                if frame < INTRO_FRAMES:
                    work = (bx + 0.10, 1.03, bz - 0.85)
                else:
                    work = (min(max(bx + 0.98, 2.6), w - 2.75), by + 1.13, min(bz + 1.12, length - 2.9))
                if next_frame == frame:
                    material = state.split("[", 1)[0]
                    rcon.command(f"item replace entity {BUILDER_NAME} weapon.mainhand with {material}")
                    bot.stdin.write(json.dumps({"cmd": "swing"}) + "\n")
                    bot.stdin.flush()

            actor = tuple(a + 0.30 * (b - a) for a, b in zip(actor, work, strict=True))
            ax, ay, az = actor
            yaw = degrees(atan2(-(aim[0] - ax), aim[2] - az))
            pitch = degrees(atan2(ay + 1.62 - aim[1], hypot(aim[0] - ax, aim[2] - az)))
            if frame < INTRO_FRAMES:
                pitch = min(pitch, 27)
            rcon.command(f"tp {BUILDER_NAME} {ox+ax:.3f} {oy+ay:.3f} {oz+az:.3f} {yaw:.2f} {pitch:.2f}")

        for placement_frame in range(max(0, frame - HIGHLIGHT_FRAMES + 1), frame + 4):
            for position in marked.get(placement_frame, []):
                age = frame - placement_frame
                fraction = age / HIGHLIGHT_FRAMES if age >= 0 else (3 + age) / 3
                emit_glint(rcon, position, blocks[position], fraction, after=age >= 0)
        return shot

    manifest = json.loads((DEFAULT_RUNTIME_DIR / "install_manifest.json").read_text())
    installed = DEFAULT_RUNTIME_DIR / manifest["game_dir"] / "resourcepacks" / pack_path.name
    shutil.copyfile(pack_path, installed)
    with tempfile.TemporaryDirectory(prefix=".robot-build-", dir=SHOWCASE_DIR) as work:
        frames = Path(work)
        shots = [camera_for_frame(frame) for frame in range(BUILD_FRAMES + REVEAL_FRAMES)]
        try:
            result = render_showcase_mode(
                {}, bounds, shots, frames, width=1280, height=720,
                time_of_day=4500, settle_seconds=0.15, capture_window_sequence=True,
                before_client=launch_bot, prepare_frame=build_frame,
                overlay_resource_pack=pack_path.name,
            )
        finally:
            if bot and bot.poll() is None:
                bot.terminate()
                bot.wait(timeout=5)
        if sum(c["captured"] for c in result["captures"]) != len(shots):
            raise RuntimeError("Robot build capture is incomplete")
        staged = frames / output.name
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(frames / "frame_%04d.jpg"),
            "-loop", "1", "-framerate", str(FPS), "-i", str(run / "reference.jpg"),
            "-ss", "85", "-i", str(TRACK), "-filter_complex_threads", "3",
            "-filter_complex",
            f"[0:v]{GAMEPLAY_CROP},scale=1872:1054:flags=lanczos,setsar=1,format=yuv420p[build];"
            "[1:v]scale=1872:1054:flags=lanczos,setsar=1,format=yuv420p[ref];"
            "[ref][build]xstack=inputs=2:layout=24_0|1944_0:fill=0x151515:shortest=1[panels];"
            "[panels]pad=3840:2160:0:552:color=0x151515,fade=t=in:s=0:n=5,"
            "fade=t=out:s=201:n=17[out];"
            "[2:a]afade=t=in:st=0:d=0.35,afade=t=out:st=6.7:d=0.6[music]",
            "-map", "[out]", "-map", "[music]", "-t", "7.3", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(staged),
        ], check=True)
        staged.replace(output)


if __name__ == "__main__":
    pack_path = SHOWCASE_DIR / PACK_NAME
    write_pack(pack_path)
    record_build(pack_path, SHOWCASE_DIR / "apple_cotai_crt_robot_placement_4k.mp4")
