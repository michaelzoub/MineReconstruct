#!/usr/bin/env python3
"""Render and compose a side-by-side Reference Photo vs. Minecraft Showcase comparison sheet.

Reads the Sponge .schem v2 reconstruction without altering any geometry, renders matching
perspectives in Minecraft Showcase mode (ModernArch 128x + Rethinking Voxels via Fabric),
and stitches each architectural reference photograph beside its Minecraft reconstruction
preserving aspect ratios with zero cropping.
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
REF_DIR = REPO_ROOT / "env" / "data" / "eval" / "bauhaus" / "hard_open_plan_interior"
sys.path.insert(0, str(RENDERING_DIR))
sys.path.insert(0, str(E2E_DIR))

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from modes import CameraShot  # noqa: E402
from render_scene import render_showcase_mode  # noqa: E402
from test_interior import SceneBounds  # noqa: E402


COMPARISON_VIEWS: list[tuple[str, Path, CameraShot]] = [
    (
        "01 — Primary Pavilion View",
        REF_DIR / "primary.jpg",
        CameraShot(
            name="01_primary_pavilion",
            pos=(13.5, 8.4, 26.2),
            target=(15.5, 8.2, 8.0),
            fov=70.0,
        ),
    ),
    (
        "02 — Reverse Gallery View",
        REF_DIR / "perspective_2.jpg",
        CameraShot(
            name="02_reverse_gallery",
            pos=(16.5, 8.4, 7.6),
            target=(14.5, 8.2, 24.5),
            fov=70.0,
        ),
    ),
    (
        "03 — Pilotis & Cantilevered Staircase",
        REF_DIR / "perspective_3.jpg",
        CameraShot(
            name="03_pilotis_staircase",
            pos=(19.2, 2.35, 28.4),
            target=(20.2, 3.2, 17.5),
            fov=72.0,
        ),
    ),
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_reference_vs_minecraft_sheet(
    views: list[tuple[str, Path, CameraShot]],
    showcase_dir: Path,
    out_path: Path,
    row_h: int = 600,
) -> Path:
    """Compose Reference Photo (left) vs. Minecraft Showcase Render (right) preserving aspect ratios."""
    pad = 20
    label_h = 34
    bg = (24, 25, 30)
    fg = (230, 233, 240)
    font = load_font(18)

    loaded: list[tuple[str, Image.Image, Image.Image]] = []
    max_ref_w = 0
    max_mc_w = 0
    for label, ref_path, shot in views:
        mc_path = showcase_dir / f"{shot.name}.png"
        ref_img = Image.open(ref_path).convert("RGB")
        mc_img = Image.open(mc_path).convert("RGB")
        ref_w = round(ref_img.width * (row_h / ref_img.height))
        mc_w = round(mc_img.width * (row_h / mc_img.height))
        ref_resized = ref_img.resize((ref_w, row_h), Image.Resampling.LANCZOS)
        mc_resized = mc_img.resize((mc_w, row_h), Image.Resampling.LANCZOS)
        max_ref_w = max(max_ref_w, ref_w)
        max_mc_w = max(max_mc_w, mc_w)
        loaded.append((label, ref_resized, mc_resized))

    total_w = pad * 3 + max_ref_w + max_mc_w
    total_h = pad * (len(loaded) + 1) + len(loaded) * (label_h + row_h)
    canvas = Image.new("RGB", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas)

    x_ref = pad
    x_mc = pad * 2 + max_ref_w

    for idx, (label, ref_img, mc_img) in enumerate(loaded):
        y0 = pad + idx * (label_h + row_h + pad)
        draw.text((x_ref + 2, y0 + 6), f"REFERENCE PHOTO | {label}", fill=fg, font=font)
        draw.text((x_mc + 2, y0 + 6), f"MINECRAFT RECONSTRUCTION (Showcase) | {label}", fill=fg, font=font)
        canvas.paste(ref_img, (x_ref, y0 + label_h))
        canvas.paste(mc_img, (x_mc, y0 + label_h))

    canvas.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Minecraft showcase views and generate Reference vs. Minecraft comparison PNG."
    )
    parser.add_argument(
        "--compose-only",
        action="store_true",
        help="Skip launching Minecraft and regenerate the comparison PNG from existing showcase captures.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_DIR / "comparison_eval_vs_showcase.png",
        help="Output comparison PNG path.",
    )
    args = parser.parse_args()

    showcase_dir = OUT_DIR / "comparison_showcase"
    showcase_res = None

    if not args.compose_only:
        schem_path = OUT_DIR / "reconstruction.schem"
        if not schem_path.exists():
            raise FileNotFoundError(f"Missing {schem_path}")

        w, h, l, blocks = parse_sponge_schem_v2(schem_path)
        bounds = SceneBounds(min_x=0, max_x=w - 1, min_y=0, max_y=h - 1, min_z=0, max_z=l - 1)
        print(f"[compare] Loaded {len(blocks)} blocks ({w}x{h}x{l}) from {schem_path}", flush=True)
        print("[compare] Rendering Minecraft SHOWCASE mode (1920x1080 ModernArch 128x + Rethinking Voxels)...", flush=True)
        showcase_res = render_showcase_mode(
            blocks=blocks,
            bounds=bounds,
            shots=[shot for _, _, shot in COMPARISON_VIEWS],
            out_dir=showcase_dir,
            width=1920,
            height=1080,
            time_of_day=1800,
            settle_seconds=2.5,
        )

    sheet_path = build_reference_vs_minecraft_sheet(COMPARISON_VIEWS, showcase_dir, args.out)
    result = {
        "ok": True,
        "scene": "bauhaus_hard_open_plan_interior (Casa de Vidro)",
        "comparison_sheet": str(sheet_path),
        "compose_only": args.compose_only,
    }
    if showcase_res is not None:
        result["showcase"] = showcase_res
        (OUT_DIR / "comparison_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"ok": True, "comparison_sheet": str(sheet_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
