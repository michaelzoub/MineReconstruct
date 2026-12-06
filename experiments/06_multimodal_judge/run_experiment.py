"""Experiment 6: Multimodal LLM Judge structured scoring across accurate vs degraded reconstructions.

Evaluates 3 Minecraft reconstructions rendered with Schematic Renderer:
1. `accurate`        — faithful study room (bookshelf wall, stone brick walls, oak floor,
                       spruce ceiling, red carpet, oak desk + chair, glass window, hanging lantern)
2. `degraded_minor`  — same shell & window, but wrong blue rug, tiny 2-block bookshelf, missing desk & lantern
3. `degraded_severe` — dirt floor, broken cobblestone walls, random obstructive pillars, missing furniture/ceiling

Scores each reconstruction against the cross-domain architectural reference image + 3 rendered views
on the 4 MineReconstruct dimensions (1-10 scale):
- compositional_fidelity
- spatial_interpretation
- visual_similarity
- multi_view_coherence
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, Field

EXP_DIR = Path(__file__).resolve().parent
RENDERS_DIR = EXP_DIR.parent / "04_rendering" / "renders" / "schematic"
REF_IMAGE = EXP_DIR / "reference_study_interior.png"

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")


class JudgeEvaluation(BaseModel):
    compositional_fidelity: float = Field(ge=1.0, le=10.0)
    spatial_interpretation: float = Field(ge=1.0, le=10.0)
    visual_similarity: float = Field(ge=1.0, le=10.0)
    multi_view_coherence: float = Field(ge=1.0, le=10.0)
    overall_score: float = Field(ge=1.0, le=10.0)
    strengths: list[str]
    defects: list[str]
    rationale: str


SYSTEM_PROMPT = """You are a strict architectural 3D scene reconstruction judge evaluating a Minecraft build against a visual interior reference image.
You will receive:
- Image 1: The target visual REFERENCE interior.
- Images 2-4: Multiple rendered perspectives of a candidate Minecraft 3D reconstruction (reference-aligned interior view, diagonal interior view, and exterior/isometric overview).

Score the candidate reconstruction strictly on a 1.0 to 10.0 scale across four dimensions:
1. compositional_fidelity: Presence, proportion, and placement of key architectural & furniture elements (bookshelf wall, window, rug, desk/chair, side table, hanging lantern).
2. spatial_interpretation: 3D room enclosure, ceiling/floor/wall geometry, doorway, walkability, and absence of obstructive clutter.
3. visual_similarity: Material palette and color fidelity (oak floor, stone brick walls, spruce ceiling, red rug, colorful bookshelves, glass window, warm lantern).
4. multi_view_coherence: Structural consistency and completeness across all rendered viewpoints without broken walls, missing sections, or viewpoint artifacts.

Respond ONLY with a valid JSON object matching this schema:
{
  "compositional_fidelity": <float 1-10>,
  "spatial_interpretation": <float 1-10>,
  "visual_similarity": <float 1-10>,
  "multi_view_coherence": <float 1-10>,
  "overall_score": <float 1-10>,
  "strengths": [<short strings>],
  "defects": [<short strings>],
  "rationale": "<concise 2-3 sentence summary>"
}
"""


def encode_image_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_prime_client() -> tuple[OpenAI, str]:
    api_key = os.environ.get("PRIME_API_KEY")
    base_url = os.environ.get("PRIME_INFERENCE_URL", "https://api.pinference.ai/api/v1")
    if not api_key:
        cfg_path = Path.home() / ".prime" / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            api_key = cfg.get("api_key")
            base_url = cfg.get("inference_url") or base_url
    if not api_key:
        raise RuntimeError("No Prime API key found in $PRIME_API_KEY or ~/.prime/config.json")
    return OpenAI(api_key=api_key, base_url=base_url), base_url


def extract_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in judge response: {text[:300]}")
    return json.loads(text[start : end + 1])


def evaluate_variant(client: OpenAI, variant: str, view_files: list[Path]) -> dict:
    content: list[dict] = [
        {"type": "text", "text": "Image 1 (REFERENCE INTERIOR):"},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(REF_IMAGE)}},
    ]
    labels = [
        "Image 2 (CANDIDATE — Reference-Aligned Interior View):",
        "Image 3 (CANDIDATE — Diagonal Interior View):",
        "Image 4 (CANDIDATE — Isometric Overview):",
    ]
    for label, img_path in zip(labels, view_files):
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}})
    content.append(
        {
            "type": "text",
            "text": "Compare the candidate Minecraft reconstruction (Images 2-4) against Image 1 (Reference) and return ONLY the JSON evaluation object.",
        }
    )

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0.0,
        max_tokens=700,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    latency_s = round(time.perf_counter() - t0, 3)
    raw_text = resp.choices[0].message.content or ""
    parsed_dict = extract_json_object(raw_text)
    validated = JudgeEvaluation.model_validate(parsed_dict)

    usage = None
    if resp.usage:
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }

    return {
        "variant": variant,
        "views_used": [p.name for p in view_files],
        "latency_s": latency_s,
        "usage": usage,
        "scores": validated.model_dump(),
    }


def main() -> None:
    if not REF_IMAGE.exists():
        raise FileNotFoundError(f"Missing reference image {REF_IMAGE}; run generate_reference.mjs first.")

    client, base_url = load_prime_client()
    variants = {
        "accurate": [
            RENDERS_DIR / "schem_accurate_01_reference_interior.png",
            RENDERS_DIR / "schem_accurate_03_diagonal_interior.png",
            RENDERS_DIR / "schem_accurate_05_isometric_cutaway.png",
        ],
        "degraded_minor": [
            RENDERS_DIR / "schem_degraded_minor_01_reference_interior.png",
            RENDERS_DIR / "schem_degraded_minor_03_diagonal_interior.png",
            RENDERS_DIR / "schem_degraded_minor_05_isometric_cutaway.png",
        ],
        "degraded_severe": [
            RENDERS_DIR / "schem_degraded_severe_01_reference_interior.png",
            RENDERS_DIR / "schem_degraded_severe_03_diagonal_interior.png",
            RENDERS_DIR / "schem_degraded_severe_05_isometric_cutaway.png",
        ],
    }

    evals = {}
    for name, paths in variants.items():
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"Missing rendered view: {p}")
        evals[name] = evaluate_variant(client, name, paths)

    s_acc = evals["accurate"]["scores"]["overall_score"]
    s_min = evals["degraded_minor"]["scores"]["overall_score"]
    s_sev = evals["degraded_severe"]["scores"]["overall_score"]

    dims = [
        "compositional_fidelity",
        "spatial_interpretation",
        "visual_similarity",
        "multi_view_coherence",
        "overall_score",
    ]
    dim_monotonic = {
        d: (
            evals["accurate"]["scores"][d]
            > evals["degraded_minor"]["scores"][d]
            > evals["degraded_severe"]["scores"][d]
        )
        for d in dims
    }

    out = {
        "judge_model": JUDGE_MODEL,
        "endpoint": base_url,
        "reference_image": REF_IMAGE.name,
        "evaluations": evals,
        "discrimination_summary": {
            "accurate_overall": s_acc,
            "degraded_minor_overall": s_min,
            "degraded_severe_overall": s_sev,
            "gap_accurate_vs_minor": round(s_acc - s_min, 2),
            "gap_minor_vs_severe": round(s_min - s_sev, 2),
            "strict_monotonic_all_dimensions": all(dim_monotonic.values()),
            "per_dimension_monotonic": dim_monotonic,
        },
    }
    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
