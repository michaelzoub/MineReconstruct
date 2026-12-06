#!/usr/bin/env python3
"""Run deterministic + multi-view multimodal verifier on art_deco/easy_lounge."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import io
from PIL import Image
from pydantic import BaseModel, Field

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[2]
E2E_DIR = REPO_ROOT / "bench" / "scripts"
EXP06_DIR = REPO_ROOT / "experiments" / "06_multimodal_judge"
TASK_DIR = REPO_ROOT / "env" / "data" / "eval" / "art_deco" / "easy_lounge"
sys.path.insert(0, str(EXP06_DIR))
sys.path.insert(0, str(E2E_DIR))

from run_experiment import extract_json_object, load_prime_client  # noqa: E402

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")


class HolisticJudgeEvaluation(BaseModel):
    compositional_fidelity: float = Field(ge=1.0, le=10.0)
    spatial_interpretation: float = Field(ge=1.0, le=10.0)
    visual_architectural_similarity: float = Field(ge=1.0, le=10.0)
    completeness: float = Field(ge=1.0, le=10.0)
    multi_view_coherence: float = Field(ge=1.0, le=10.0)
    overall_score: float = Field(ge=1.0, le=10.0)
    per_view_observations: list[str]
    strengths: list[str]
    defects: list[str]
    rationale: str


def encode_img(path: Path, max_dim: int = 960) -> str:
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_eval_views() -> list[tuple[str, Path]]:
    renders_dir = OUT_DIR / "eval_renders"
    cfg = {
        "full_schem": str(OUT_DIR / "reconstruction.schem"),
        "cutaway_schem": str(OUT_DIR / "reconstruction_cutaway.schem"),
        "out_dir": str(renders_dir),
        "min_occupied": [0, 0, 0],
        "views": [
            {
                "name": "01_reference_aligned",
                "use_cutaway": False,
                "preset": "perspective",
                "localPos": [7.2, 2.85, 13.8],
                "localTarget": [7.2, 2.75, 1.0],
                "fov": 72,
                "width": 800,
                "height": 600,
            },
            {
                "name": "02_diagonal_left",
                "use_cutaway": False,
                "preset": "perspective",
                "localPos": [3.2, 2.75, 13.4],
                "localTarget": [11.0, 2.6, 3.0],
                "fov": 74,
                "width": 800,
                "height": 600,
            },
            {
                "name": "03_diagonal_right",
                "use_cutaway": False,
                "preset": "perspective",
                "localPos": [11.8, 2.75, 13.2],
                "localTarget": [3.5, 2.6, 3.0],
                "fov": 74,
                "width": 800,
                "height": 600,
            },
            {
                "name": "04_opposite_back_wall",
                "use_cutaway": False,
                "preset": "perspective",
                "localPos": [7.0, 2.75, 5.2],
                "localTarget": [7.5, 2.5, 14.8],
                "fov": 74,
                "width": 800,
                "height": 600,
            },
            {
                "name": "05_top_down_cutaway",
                "use_cutaway": True,
                "preset": "perspective",
                "localPos": [8.0, 21.0, 8.2],
                "localTarget": [8.0, 1.0, 8.0],
                "fov": 56,
                "width": 800,
                "height": 600,
            },
            {
                "name": "06_isometric_cutaway",
                "use_cutaway": True,
                "preset": "isometric",
                "isoPitch": 36,
                "isoYaw": 45,
                "width": 800,
                "height": 600,
            },
        ],
    }
    cfg_path = OUT_DIR / "eval_render_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    proc = subprocess.run(
        ["node", str(E2E_DIR / "render_views.mjs"), str(cfg_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    _ = json.loads(proc.stdout)
    return [
        ("Reference-Aligned View (Standardized Eval)", renders_dir / "01_reference_aligned.png"),
        ("Diagonal Left Interior View", renders_dir / "02_diagonal_left.png"),
        ("Diagonal Right Interior View", renders_dir / "03_diagonal_right.png"),
        ("Opposite View (Inferred Back Wall & Entry)", renders_dir / "04_opposite_back_wall.png"),
        ("Top-Down Ceiling Cutaway", renders_dir / "05_top_down_cutaway.png"),
        ("Isometric Ceiling Cutaway", renders_dir / "06_isometric_cutaway.png"),
    ]


def run_judge(
    ref_image: Path,
    views: list[tuple[str, Path]],
    task_meta: dict[str, Any],
) -> dict[str, Any]:
    client, base_url = load_prime_client()
    criteria = task_meta["verifier_private"]["evaluation_criteria"]
    characteristics = task_meta["verifier_private"]["architectural_characteristics"]

    system_prompt = (
        "You are a strict architectural 3D scene reconstruction judge evaluating a Minecraft build "
        "against a real architectural interior photograph.\n"
        "Evaluate ALL rendered perspectives holistically rather than disproportionately rewarding "
        "the reference-aligned view. Penalize missing architectural elements, unfinished rooms, "
        "or single-viewpoint facades.\n\n"
        "Task-specific architectural characteristics:\n"
        + "\n".join(f"- {c}" for c in characteristics)
        + "\n\nTask-specific evaluation criteria:\n"
        + "\n".join(f"- {c}" for c in criteria)
        + "\n\nScore strictly on a 1.0 to 10.0 scale across all five dimensions:\n"
        "1. compositional_fidelity: Presence, proportion, and placement of architectural, furniture, artwork, and lighting elements.\n"
        "2. spatial_interpretation: 3D room enclosure, scale, circulation, and plausible completion of unseen areas.\n"
        "3. visual_architectural_similarity: Material palette, color harmony, architectural style, and lighting translation within Minecraft.\n"
        "4. completeness: Finished interior across all walls, floor, ceiling, corners, and inferred rear/adjacent zones.\n"
        "5. multi_view_coherence: Structural and visual consistency across ALL viewpoints without flat facades or broken geometry.\n\n"
        "Respond ONLY with a valid JSON object:\n"
        "{\n"
        '  "per_view_observations": [<1 concise observation per candidate view>],\n'
        '  "strengths": [<short strings>],\n'
        '  "defects": [<short strings>],\n'
        '  "compositional_fidelity": <float 1-10>,\n'
        '  "spatial_interpretation": <float 1-10>,\n'
        '  "visual_architectural_similarity": <float 1-10>,\n'
        '  "completeness": <float 1-10>,\n'
        '  "multi_view_coherence": <float 1-10>,\n'
        '  "overall_score": <float 1-10>,\n'
        '  "rationale": "<concise 2-4 sentence summary>"\n'
        "}"
    )

    content: list[dict[str, Any]] = [
        {"type": "text", "text": "Image 1 (ARCHITECTURAL REFERENCE PHOTOGRAPH):"},
        {"type": "image_url", "image_url": {"url": encode_img(ref_image)}},
    ]
    for idx, (label, path) in enumerate(views, start=2):
        content.append({"type": "text", "text": f"Image {idx} (CANDIDATE — {label}):"})
        content.append({"type": "image_url", "image_url": {"url": encode_img(path)}})
    content.append(
        {
            "type": "text",
            "text": "Evaluate the candidate reconstruction holistically across all views against Image 1 and return ONLY the JSON object.",
        }
    )

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0.0,
        max_tokens=1100,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    latency_s = round(time.perf_counter() - t0, 3)
    raw = resp.choices[0].message.content or ""
    parsed = extract_json_object(raw)
    validated = HolisticJudgeEvaluation.model_validate(parsed)

    usage = None
    if resp.usage:
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
    return {
        "judge_model": JUDGE_MODEL,
        "endpoint": base_url,
        "latency_s": latency_s,
        "usage": usage,
        "views_used": [p.name for _, p in views],
        "scores": validated.model_dump(),
    }


def main() -> None:
    task_meta = json.loads((TASK_DIR / "task.json").read_text())
    ref_image = TASK_DIR / "primary.jpg"
    eval_report = json.loads((OUT_DIR / "evaluation_report.json").read_text())

    views = render_eval_views()
    judge_eval = run_judge(ref_image, views, task_meta)

    # Also run a diagnostic pass replacing view 1 with the Showcase render to see shader vs vanilla delta
    showcase_views = [
        ("Reference-Aligned View (Showcase ModernArch + Rethinking Voxels)", OUT_DIR / "comparison_showcase" / "01_reference_aligned.png"),
        ("Diagonal Left View (Showcase ModernArch + Rethinking Voxels)", OUT_DIR / "comparison_showcase" / "02_diagonal_lounge.png"),
        *views[2:],
    ]
    judge_showcase = run_judge(ref_image, showcase_views, task_meta)

    out = {
        "task_id": task_meta["task_id"],
        "deterministic": {
            "bounds": eval_report["bounds"],
            "blocks_placed": eval_report["blocks_placed"],
            "schema_violations": len(eval_report["violations"]),
            "navigability": eval_report["navigability"],
        },
        "judge_standardized_eval_mode": judge_eval,
        "judge_with_showcase_views": judge_showcase,
    }
    (OUT_DIR / "verifier_scores.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
