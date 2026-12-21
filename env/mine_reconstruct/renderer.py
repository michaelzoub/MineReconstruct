"""Decoupled trusted SceneRenderer interface for MineReconstruct.

Separates headless evaluation rendering from lightweight world simulation so:
- Simulation rollouts remain ~20-24 MB RSS with zero JVM or browser overhead.
- Rendering operates strictly on immutable `WorldSnapshot` objects and environment-owned
  camera specifications (`PlannedCameraPortfolio` or bounded `RenderShotSpec`).

NOTE (Gate 2 Licensing Status):
The current evaluation backend wraps `env/rendering/eval_renderer.mjs` (`schematic-renderer@1.6.1`,
which is licensed AGPL-3.0-only). Decoupling behind `SceneRenderer` allows swapping in a
permissive MIT/Apache renderer or pooled GPU worker without touching simulation or evaluation logic.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Literal, Protocol

from .camera_planner import PlannedCameraPortfolio
from .world import WorldSnapshot

_ENV_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_RENDERER_SCRIPT = _ENV_DIR / "rendering" / "eval_renderer.mjs"


@dataclass(frozen=True)
class RenderShotSpec:
    """Single camera render request against a WorldSnapshot."""

    name: str
    pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov: float = 74.0
    preset: Literal["perspective", "isometric"] = "perspective"
    cutaway: bool = False
    iso_pitch: float = 36.0
    iso_yaw: float = 45.0
    role: str = "custom"


@dataclass(frozen=True)
class RenderResult:
    """Structured output returned by a SceneRenderer backend."""

    backend: str
    license_note: str
    total_wall_ms: float
    captures: list[dict[str, Any]]
    errors: list[str]
    full_schem_path: str | None = None
    cutaway_schem_path: str | None = None


class SceneRenderer(Protocol):
    """Protocol for decoupled trusted evaluation renderers."""

    def render_shots(
        self,
        snapshot: WorldSnapshot,
        shots: list[RenderShotSpec],
        out_dir: Path,
        *,
        cutaway_y: int | None = None,
        width: int = 800,
        height: int = 600,
    ) -> RenderResult: ...


class EvaluationSceneRenderer:
    """Standardized headless evaluation renderer (vanilla textures, neutral lighting)."""

    BACKEND_NAME = "schematic_headless_eval"
    LICENSE_NOTE = (
        "Validation backend uses schematic-renderer@1.6.1 (AGPL-3.0-only); "
        "production renderer licensing tracked in DESIGN.md Gate 2."
    )

    def __init__(
        self,
        renderer_script: Path = DEFAULT_EVAL_RENDERER_SCRIPT,
        *,
        enable_ssao: bool = True,
        timeout_s: float = 90.0,
    ) -> None:
        self.renderer_script = renderer_script
        self.enable_ssao = enable_ssao
        self.timeout_s = timeout_s

    def render_portfolio(
        self,
        snapshot: WorldSnapshot,
        portfolio: PlannedCameraPortfolio,
        out_dir: Path,
        *,
        width: int = 800,
        height: int = 600,
    ) -> RenderResult:
        """Render every camera in a trusted `PlannedCameraPortfolio`."""
        shots = [
            RenderShotSpec(
                name=c.name,
                pos=c.pos,
                look_at=c.look_at,
                fov=c.fov,
                preset=c.preset,
                cutaway=c.cutaway,
                iso_pitch=c.iso_pitch,
                iso_yaw=c.iso_yaw,
                role=c.role,
            )
            for c in portfolio.cameras
        ]
        return self.render_shots(
            snapshot,
            shots=shots,
            out_dir=out_dir,
            cutaway_y=portfolio.cutaway_y,
            width=width,
            height=height,
        )

    def render_shots(
        self,
        snapshot: WorldSnapshot,
        shots: list[RenderShotSpec],
        out_dir: Path,
        *,
        cutaway_y: int | None = None,
        width: int = 800,
        height: int = 600,
    ) -> RenderResult:
        """Export Sponge `.schem` v2 (full + cutaway) and render all shots headlessly."""
        out_dir.mkdir(parents=True, exist_ok=True)
        if not snapshot.blocks:
            return RenderResult(
                backend=self.BACKEND_NAME,
                license_note=self.LICENSE_NOTE,
                total_wall_ms=0.0,
                captures=[],
                errors=["Snapshot contains 0 blocks; nothing to render."],
            )
        if not self.renderer_script.exists():
            raise FileNotFoundError(
                f"Evaluation renderer script not found: {self.renderer_script}"
            )

        b = snapshot.bounds
        effective_cutaway_y = (
            cutaway_y if cutaway_y is not None else max(b.min_y + 1, b.max_y - 1)
        )

        # Shift world-space coordinates to schematic-local coordinates (`pos - min_occupied`)
        min_full = snapshot.min_occupied()
        min_cut = snapshot.min_occupied(max_y_clip=effective_cutaway_y)

        with tempfile.TemporaryDirectory(prefix="minereconstruct_eval_render_") as tmp:
            tmp_dir = Path(tmp)
            full_schem = tmp_dir / "scene_full.schem"
            cut_schem = tmp_dir / "scene_cutaway.schem"
            snapshot.export_sponge_schem_v2(full_schem)
            snapshot.export_sponge_schem_v2(cut_schem, max_y_clip=effective_cutaway_y)

            shot_dicts = []
            for s in shots:
                origin = min_cut if s.cutaway else min_full
                local_pos = [
                    round(s.pos[0] - origin[0], 3),
                    round(s.pos[1] - origin[1], 3),
                    round(s.pos[2] - origin[2], 3),
                ]
                local_tgt = [
                    round(s.look_at[0] - origin[0], 3),
                    round(s.look_at[1] - origin[1], 3),
                    round(s.look_at[2] - origin[2], 3),
                ]
                shot_dicts.append(
                    {
                        "name": s.name,
                        "pos": local_pos,
                        "target": local_tgt,
                        "fov": s.fov,
                        "preset": s.preset,
                        "cutaway": s.cutaway,
                        "isoPitch": s.iso_pitch,
                        "isoYaw": s.iso_yaw,
                    }
                )

            cfg = {
                "schem_path": str(full_schem),
                "cutaway_schem_path": str(cut_schem),
                "overlay_pack_path": None,
                "out_dir": str(out_dir.resolve()),
                "width": width,
                "height": height,
                "enable_ssao": self.enable_ssao,
                "shots": shot_dicts,
            }
            cfg_path = tmp_dir / "render_cfg.json"
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

            t0 = time.perf_counter()
            proc = subprocess.run(
                ["node", str(self.renderer_script), "--config", str(cfg_path)],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if proc.returncode != 0:
                raise RuntimeError(
                    f"eval_renderer.mjs failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            parsed = json.loads(proc.stdout)
            role_by_name = {s.name: s.role for s in shots}
            captures: list[dict[str, Any]] = []
            errors: list[str] = []

            for batch_key in ("full", "cutaway"):
                batch = parsed.get(batch_key)
                if not batch:
                    continue
                for cap in batch.get("captures", []):
                    cap_entry = dict(cap)
                    cap_entry["role"] = role_by_name.get(cap["name"], "custom")
                    captures.append(cap_entry)
                errors.extend(batch.get("errors", []))

            # Preserve original shot ordering
            order = {s.name: idx for idx, s in enumerate(shots)}
            captures.sort(key=lambda c: order.get(c["name"], 999))

            return RenderResult(
                backend=self.BACKEND_NAME,
                license_note=self.LICENSE_NOTE,
                total_wall_ms=wall_ms,
                captures=captures,
                errors=errors,
            )


@dataclass(frozen=True)
class ComparisonViewSpec:
    """Single viewpoint specification for Reference / Evaluation / Showcase comparison."""

    label: str
    shot: RenderShotSpec
    reference_image: Path | None = None


@dataclass(frozen=True)
class ComparisonRenderResult:
    """Artifacts produced by `render_comparison_eval_vs_showcase`."""

    comparison_sheet: Path
    evaluation_dir: Path
    showcase_dir: Path
    results_json: Path
    showcase_available: bool
    evaluation_captures: list[dict[str, Any]]
    showcase_captures: list[dict[str, Any]]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "comparison_sheet": str(self.comparison_sheet),
            "evaluation_dir": str(self.evaluation_dir),
            "showcase_dir": str(self.showcase_dir),
            "results_json": str(self.results_json),
            "showcase_available": self.showcase_available,
            "evaluation_captures": self.evaluation_captures,
            "showcase_captures": self.showcase_captures,
            "errors": self.errors,
        }


def _load_pil_font(size: int) -> Any:
    from PIL import ImageFont

    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:  # noqa: BLE001
                pass
    return ImageFont.load_default()


def build_eval_vs_showcase_sheet(
    views: list[ComparisonViewSpec],
    eval_dir: Path,
    showcase_dir: Path,
    out_path: Path,
    *,
    include_showcase: bool = True,
    row_h: int = 540,
) -> Path:
    """Compose a side-by-side comparison PNG preserving exact aspect ratios (zero cropping).

    Each row renders available columns for one viewpoint:
      [REFERENCE PHOTO (if provided)] | EVALUATION MODE (Vanilla) | [SHOWCASE MODE (if captured)]
    """
    from PIL import Image, ImageDraw

    pad = 20
    label_h = 34
    bg = (24, 25, 30)
    fg = (232, 235, 242)
    font = _load_pil_font(17)

    rows_data: list[list[tuple[str, Any]]] = []
    for v in views:
        cols: list[tuple[str, Any]] = []
        if v.reference_image is not None and v.reference_image.exists():
            ref_im = Image.open(v.reference_image).convert("RGB")
            ref_w = max(1, round(ref_im.width * (row_h / ref_im.height)))
            cols.append(
                (
                    f"REFERENCE PHOTO | {v.label}",
                    ref_im.resize((ref_w, row_h), Image.Resampling.LANCZOS),
                )
            )

        eval_png = eval_dir / f"{v.shot.name}.png"
        if eval_png.exists():
            ev_im = Image.open(eval_png).convert("RGB")
            ev_w = max(1, round(ev_im.width * (row_h / ev_im.height)))
            cols.append(
                (
                    f"EVALUATION MODE (Vanilla) | {v.label}",
                    ev_im.resize((ev_w, row_h), Image.Resampling.LANCZOS),
                )
            )

        if include_showcase:
            sc_png = showcase_dir / f"{v.shot.name}.png"
            if sc_png.exists():
                sc_im = Image.open(sc_png).convert("RGB")
                sc_w = max(1, round(sc_im.width * (row_h / sc_im.height)))
                cols.append(
                    (
                        f"SHOWCASE MODE (ModernArch + Rethinking Voxels) | {v.label}",
                        sc_im.resize((sc_w, row_h), Image.Resampling.LANCZOS),
                    )
                )

        if cols:
            rows_data.append(cols)

    if not rows_data:
        raise FileNotFoundError(
            f"No comparison images found in {eval_dir} or {showcase_dir} to compose {out_path}"
        )

    max_cols = max(len(r) for r in rows_data)
    col_widths = [0] * max_cols
    for r in rows_data:
        for c_idx, (_, im) in enumerate(r):
            col_widths[c_idx] = max(col_widths[c_idx], im.width)

    total_w = pad * (max_cols + 1) + sum(col_widths)
    total_h = pad * (len(rows_data) + 1) + len(rows_data) * (label_h + row_h)
    canvas = Image.new("RGB", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas)

    col_x: list[int] = []
    cur_x = pad
    for cw in col_widths:
        col_x.append(cur_x)
        cur_x += cw + pad

    def _truncate_text(text: str, max_px: int) -> str:
        if draw.textlength(text, font=font) <= max_px:
            return text
        ellipsis = "..."
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if draw.textlength(text[:mid].rstrip() + ellipsis, font=font) <= max_px:
                lo = mid
            else:
                hi = mid - 1
        return (text[:lo].rstrip() + ellipsis) if lo > 0 else ellipsis

    for r_idx, r in enumerate(rows_data):
        y0 = pad + r_idx * (label_h + row_h + pad)
        for c_idx, (title, im) in enumerate(r):
            x0 = col_x[c_idx]
            clipped_title = _truncate_text(title, max(40, col_widths[c_idx] - 6))
            draw.text((x0 + 2, y0 + 6), clipped_title, fill=fg, font=font)
            canvas.paste(im, (x0, y0 + label_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def render_comparison_eval_vs_showcase(
    snapshot: WorldSnapshot,
    out_dir: Path,
    *,
    views: list[ComparisonViewSpec] | None = None,
    portfolio: PlannedCameraPortfolio | None = None,
    reference_image: Path | None = None,
    additional_perspectives: tuple[Path, ...] | list[Path] | None = None,
    eval_width: int = 800,
    eval_height: int = 600,
    showcase_width: int = 1920,
    showcase_height: int = 1080,
    time_of_day: int = 2400,
    settle_seconds: float = 2.5,
    enable_showcase: bool = True,
    compose_only: bool = False,
    sheet_filename: str = "comparison_eval_vs_showcase.png",
    row_h: int = 540,
) -> ComparisonRenderResult:
    """Render Evaluation vs. Showcase comparison views and always compose `comparison_eval_vs_showcase.png`.

    Gracefully falls back to Reference vs. Evaluation mode if the Showcase Fabric 1.20.4
    client runtime is not installed or unavailable on the current host.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "comparison_evaluation"
    showcase_dir = out_dir / "comparison_showcase"
    eval_dir.mkdir(parents=True, exist_ok=True)
    showcase_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / sheet_filename
    results_json = out_dir / "comparison_results.json"

    resolved_views = list(views) if views is not None else []
    if not resolved_views:
        if portfolio is not None:
            persp_cams = [c for c in portfolio.cameras if not c.cutaway and c.preset == "perspective"]
            extra_refs = list(additional_perspectives or [])
            for idx, cam in enumerate(persp_cams[:3]):
                ref_p = reference_image if idx == 0 else (extra_refs[idx - 1] if idx - 1 < len(extra_refs) else None)
                resolved_views.append(
                    ComparisonViewSpec(
                        label=f"{idx + 1:02d} — {cam.name}",
                        shot=RenderShotSpec(
                            name=cam.name,
                            pos=cam.pos,
                            look_at=cam.look_at,
                            fov=cam.fov,
                            preset="perspective",
                            cutaway=False,
                            role=cam.role,
                        ),
                        reference_image=ref_p,
                    )
                )
        else:
            cam = snapshot.canonical_reference_camera
            resolved_views.append(
                ComparisonViewSpec(
                    label="01 — Reference-Aligned View",
                    shot=RenderShotSpec(
                        name="01_reference_aligned",
                        pos=cam.pos,
                        look_at=cam.look_at,
                        fov=cam.fov,
                        preset="perspective",
                        cutaway=False,
                        role="reference_aligned",
                    ),
                    reference_image=reference_image,
                )
            )

    errors: list[str] = []
    eval_captures: list[dict[str, Any]] = []
    showcase_captures: list[dict[str, Any]] = []
    showcase_meta: dict[str, Any] | None = None
    showcase_ok = False

    if not compose_only:
        # 1. Headless Evaluation Mode renders (standardized vanilla)
        try:
            eval_renderer = EvaluationSceneRenderer()
            eval_res = eval_renderer.render_shots(
                snapshot,
                shots=[v.shot for v in resolved_views],
                out_dir=eval_dir,
                width=eval_width,
                height=eval_height,
            )
            eval_captures = list(eval_res.captures)
            errors.extend(eval_res.errors)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Evaluation comparison render failed: {exc}")

        # 2. Live Minecraft 1.20.4 Showcase Mode renders (ModernArch 128x + Rethinking Voxels)
        if enable_showcase:
            rendering_dir = _ENV_DIR / "rendering"
            manifest_path = rendering_dir / "runtime" / "install_manifest.json"
            if manifest_path.exists():
                import sys

                if str(rendering_dir) not in sys.path:
                    sys.path.insert(0, str(rendering_dir))
                try:
                    from modes import CameraShot  # type: ignore[import-not-found]
                    from render_scene import render_showcase_mode  # type: ignore[import-not-found]
                    from test_interior import SceneBounds  # type: ignore[import-not-found]

                    b = snapshot.bounds
                    sc_bounds = SceneBounds(
                        min_x=b.min_x,
                        max_x=b.max_x,
                        min_y=b.min_y,
                        max_y=b.max_y,
                        min_z=b.min_z,
                        max_z=b.max_z,
                    )
                    sc_shots = [
                        CameraShot(
                            name=v.shot.name,
                            pos=v.shot.pos,
                            target=v.shot.look_at,
                            fov=v.shot.fov,
                        )
                        for v in resolved_views
                    ]
                    showcase_meta = render_showcase_mode(
                        blocks=dict(snapshot.blocks),
                        bounds=sc_bounds,
                        shots=sc_shots,
                        out_dir=showcase_dir,
                        width=showcase_width,
                        height=showcase_height,
                        time_of_day=time_of_day,
                        settle_seconds=settle_seconds,
                        entities=list(snapshot.entities),
                    )
                    showcase_captures = list(showcase_meta.get("captures", []))
                    showcase_ok = bool(
                        showcase_meta.get("joined_server")
                        and any(c.get("captured") for c in showcase_captures)
                    )
                    if not showcase_ok:
                        errors.append("Showcase client did not produce captured frames.")
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Showcase comparison render unavailable: {exc}")
            else:
                errors.append(
                    f"Showcase runtime not installed at {manifest_path}; composed Evaluation-only sheet."
                )
    else:
        showcase_ok = any((showcase_dir / f"{v.shot.name}.png").exists() for v in resolved_views)

    build_eval_vs_showcase_sheet(
        resolved_views,
        eval_dir=eval_dir,
        showcase_dir=showcase_dir,
        out_path=sheet_path,
        include_showcase=showcase_ok or any((showcase_dir / f"{v.shot.name}.png").exists() for v in resolved_views),
        row_h=row_h,
    )

    payload: dict[str, Any] = {
        "ok": True,
        "comparison_sheet": str(sheet_path),
        "evaluation_dir": str(eval_dir),
        "showcase_dir": str(showcase_dir),
        "showcase_available": showcase_ok,
        "compose_only": compose_only,
        "evaluation_captures": eval_captures,
        "errors": errors,
    }
    if showcase_meta is not None:
        payload["showcase"] = showcase_meta
    results_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return ComparisonRenderResult(
        comparison_sheet=sheet_path,
        evaluation_dir=eval_dir,
        showcase_dir=showcase_dir,
        results_json=results_json,
        showcase_available=showcase_ok,
        evaluation_captures=eval_captures,
        showcase_captures=showcase_captures,
        errors=errors,
    )
