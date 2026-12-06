#!/usr/bin/env python3
"""Render Minecraft Showcase views of Art Deco easy_lounge and compose Reference vs. Minecraft PNG.

Uses the exact canonical reference camera pose validated during the construction-phase
alignment checkpoint so the angle and aim direction match primary.jpg 1:1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
RENDERING_DIR = REPO_ROOT / "env" / "rendering"
E2E_DIR = REPO_ROOT / "bench" / "scripts"
REF_IMAGE = REPO_ROOT / "env" / "data" / "eval" / "art_deco" / "easy_lounge" / "primary.jpg"
sys.path.insert(0, str(RENDERING_DIR))
sys.path.insert(0, str(E2E_DIR))

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from modes import CameraShot  # noqa: E402
from render_scene import render_showcase_mode  # noqa: E402
from test_interior import SceneBounds  # noqa: E402


SHOWCASE_SHOTS: list[CameraShot] = [
    CameraShot(
        name="01_reference_aligned",
        pos=(7.2, 2.85, 13.8),
        target=(7.2, 2.75, 1.0),
        fov=72.0,
    ),
    CameraShot(
        name="02_diagonal_lounge",
        pos=(3.2, 2.75, 13.4),
        target=(11.0, 2.6, 3.0),
        fov=72.0,
    ),
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_comparison_png(ref_path: Path, mc_path: Path, out_path: Path, row_h: int = 720) -> Path:
    """Compose Reference Photo (left) vs. Minecraft Showcase Render (right) preserving aspect ratios."""
    pad = 22
    label_h = 36
    bg = (24, 25, 30)
    fg = (232, 235, 242)
    font = load_font(19)

    ref_img = Image.open(ref_path).convert("RGB")
    mc_img = Image.open(mc_path).convert("RGB")

    ref_w = round(ref_img.width * (row_h / ref_img.height))
    mc_w = round(mc_img.width * (row_h / mc_img.height))
    ref_resized = ref_img.resize((ref_w, row_h), Image.Resampling.LANCZOS)
    mc_resized = mc_img.resize((mc_w, row_h), Image.Resampling.LANCZOS)

    total_w = pad * 3 + ref_w + mc_w
    total_h = pad * 2 + label_h + row_h
    canvas = Image.new("RGB", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas)

    x_ref = pad
    x_mc = pad * 2 + ref_w
    draw.text((x_ref + 2, pad + 6), "REFERENCE PHOTO | Art Deco Cocktail Lounge (easy_lounge)", fill=fg, font=font)
    draw.text((x_mc + 2, pad + 6), "MINECRAFT RECONSTRUCTION (Showcase) | Canonical Reference Angle", fill=fg, font=font)

    canvas.paste(ref_resized, (x_ref, pad + label_h))
    canvas.paste(mc_resized, (x_mc, pad + label_h))
    canvas.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Minecraft Showcase views of art_deco_easy_lounge and compose Reference vs. Minecraft PNG."
    )
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "comparison_reference_vs_minecraft.png",
    )
    args = parser.parse_args()

    showcase_dir = OUT_DIR / "comparison_showcase"
    showcase_res = None

    if not args.compose_only:
        schem_path = OUT_DIR / "reconstruction.schem"
        w, h, l, blocks = parse_sponge_schem_v2(schem_path)
        bounds = SceneBounds(min_x=0, max_x=w - 1, min_y=0, max_y=h - 1, min_z=0, max_z=l - 1)
        print(f"[compare] Loaded {len(blocks)} blocks ({w}x{h}x{l}) from {schem_path}", flush=True)
        print("[compare] Rendering Showcase mode (1920x1080 ModernArch 128x + Rethinking Voxels)...", flush=True)
        # Evening/night time_of_day=15000 lets warm interior Art Deco sconces, lamps, candles & cove light glow richly!
        showcase_res = render_showcase_mode(
            blocks=blocks,
            bounds=bounds,
            shots=SHOWCASE_SHOTS,
            out_dir=showcase_dir,
            width=1920,
            height=1080,
            time_of_day=15000,
            settle_seconds=2.5,
        )

    out_png = build_comparison_png(
        REF_IMAGE,
        showcase_dir / "01_reference_aligned.png",
        args.out,
    )
    if showcase_res is not None:
        (OUT_DIR / "comparison_results.json").write_text(
            json.dumps(
                {
                    "ok": True,
                    "scene": "art_deco_easy_lounge",
                    "comparison_sheet": str(out_png),
                    "showcase": showcase_res,
                },
                indent=2,
            )
            + "\n"
        )
    print(json.dumps({"ok": True, "comparison_sheet": str(out_png)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
