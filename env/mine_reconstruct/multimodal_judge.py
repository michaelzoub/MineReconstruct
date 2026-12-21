"""Holistic 5-axis multi-view multimodal judge for MineReconstruct.

Trusted evaluation component (never exposed to the untrusted agent):
- Evaluates reconstructions holistically across ALL rendered perspectives:
  `REFERENCE-ALIGNED`, `INTERIOR COVERAGE VIEW 1..K`, `TOP-DOWN CUTAWAY`, `DIAGONAL CUTAWAY`.
- Scores 5 individual dimensions (1.0-10.0) validated via Pydantic:
  1. `compositional_fidelity`
  2. `spatial_interpretation`
  3. `visual_architectural_similarity`
  4. `completeness`
  5. `multi_view_coherence`
- Requires `per_view_observations` and `defects` BEFORE numeric scores to reduce
  first-image anchoring bias toward the reference-aligned perspective.
- Explicitly penalizes missing architectural elements, unfinished interiors/back walls/
  ceilings, empty self-consistent boxes, and single-viewpoint "Potemkin/billboard" facades.
- Intentionally does NOT commit to production RL reward weights or aggregation formulas
  (Principle 5: Deferred Shared Pipeline).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import time
from typing import Any, Literal

from PIL import Image
from pydantic import BaseModel, Field

from .dataset import VerifierPrivateContext

DEFAULT_JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "google/gemma-4-31b-it")
DEFAULT_INFERENCE_URL = os.environ.get(
    "PRIME_INFERENCE_URL", "https://api.pinference.ai/api/v1"
)

VIEW_ROLE_LABELS: dict[str, str] = {
    "reference_aligned": "REFERENCE-ALIGNED",
    "interior_coverage": "INTERIOR COVERAGE VIEW",
    "top_down_cutaway": "TOP-DOWN CUTAWAY",
    "isometric_cutaway": "DIAGONAL CUTAWAY",
}

FAILURE_MODE_TAGS = Literal[
    "single_viewpoint_facade",
    "missing_back_wall",
    "missing_ceiling",
    "unfinished_interior",
    "empty_box",
    "missing_primary_elements",
    "heuristic_or_inaccurate_objects",
    "blocked_circulation",
    "floating_or_broken_geometry",
]

OBJECT_VERDICT = Literal[
    "accurate",
    "heuristic_substitute",
    "inaccurate",
    "missing",
]


class ViewObservation(BaseModel):
    """Per-viewpoint observation emitted BEFORE numeric scoring."""

    view_label: str
    observation: str


class ObjectVerificationItem(BaseModel):
    """Per-object fidelity audit emitted BEFORE numeric scoring."""

    reference_object: str
    candidate_representation: str
    verdict: OBJECT_VERDICT
    notes: str


class HolisticJudgeEvaluation(BaseModel):
    """Structured 5-axis holistic evaluation output (observations & object audit before numeric scores)."""

    per_view_observations: list[ViewObservation] = Field(min_length=1)
    object_verifications: list[ObjectVerificationItem] = Field(default_factory=list)
    strengths: list[str]
    defects: list[str]
    detected_failure_modes: list[str] = Field(default_factory=list)
    compositional_fidelity: float = Field(ge=1.0, le=10.0)
    spatial_interpretation: float = Field(ge=1.0, le=10.0)
    visual_architectural_similarity: float = Field(ge=1.0, le=10.0)
    completeness: float = Field(ge=1.0, le=10.0)
    multi_view_coherence: float = Field(ge=1.0, le=10.0)
    rationale: str

    def individual_scores(self) -> dict[str, float]:
        """Return all 5 individual dimension scores without imposing reward weights."""
        return {
            "compositional_fidelity": self.compositional_fidelity,
            "spatial_interpretation": self.spatial_interpretation,
            "visual_architectural_similarity": self.visual_architectural_similarity,
            "completeness": self.completeness,
            "multi_view_coherence": self.multi_view_coherence,
        }


@dataclass(frozen=True)
class CandidateViewImage:
    """Trusted rendered view paired with its explicit perspective label."""

    label: str
    image_path: Path
    role: str = "custom"


@dataclass(frozen=True)
class JudgeCallReport:
    """Full audit record for a single multimodal judge evaluation call."""

    judge_model: str
    endpoint: str
    latency_s: float
    views_used: tuple[str, ...]
    evaluation: HolisticJudgeEvaluation
    usage: dict[str, int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_model": self.judge_model,
            "endpoint": self.endpoint,
            "latency_s": self.latency_s,
            "views_used": list(self.views_used),
            "usage": self.usage,
            "individual_scores": self.evaluation.individual_scores(),
            "evaluation": self.evaluation.model_dump(),
        }


HOLISTIC_JUDGE_SYSTEM_PROMPT = """You are a strict architectural 3D scene reconstruction judge evaluating a candidate Minecraft build against a visual architectural reference.

CRITICAL HOLISTIC EVALUATION RULES:
1. Evaluate ALL rendered perspectives holistically. DO NOT disproportionately reward the REFERENCE-ALIGNED view alone.
2. You MUST inspect and describe EVERY candidate perspective in `per_view_observations`, audit EVERY distinct object in `object_verifications`, and enumerate all `defects` BEFORE assigning numeric scores.
3. Per-object verification (`object_verifications`):
   - Pinpoint EVERY distinct architectural element, furniture piece, fixture, surface feature, and decor object visible in the reference (e.g., specific chairs/sofas/tables, lighting fixtures/chandeliers/sconces, rugs, columns/arches, doors/windows, stairs/railings, shelving/cabinets, plants, murals/screens).
   - For each object, inspect what the candidate actually built (`candidate_representation`) and classify `verdict` strictly as:
     - `"accurate"`: genuinely resembles the reference object in form, scale, placement, and material/color within Minecraft's palette.
     - `"heuristic_substitute"`: a generic Minecraft cliché/shortcut or lazy placeholder that does NOT actually look like the reference object (e.g., generic stair-block chairs, plain solid cubes, random lanterns/glowstone, or boilerplate furniture heuristics instead of faithfully modeling the reference item).
     - `"inaccurate"`: wrong object type, wrong material/color, broken proportions, or wrong placement compared to the reference.
     - `"missing"`: present in the reference but omitted in the build.
   - Penalize `heuristic_substitute` and `inaccurate` objects directly in `visual_architectural_similarity` and `compositional_fidelity` (and tag `heuristic_or_inaccurate_objects` in `detected_failure_modes` when widespread).
4. Explicitly penalize:
   - Single-viewpoint "Potemkin / billboard" facades that look plausible from the reference camera but collapse into flat walls, empty shells, or missing backs from alternate interior or cutaway angles (`completeness <= 3.0` and `multi_view_coherence <= 3.0`).
   - Missing architectural elements, unfinished rooms, missing back walls, missing ceilings/roofs, placeholder/empty zones, or floating/disconnected geometry.
   - Empty or bare self-consistent boxes: `multi_view_coherence` MUST be grounded in substantive reference-aligned 3D geometry; a hollow empty box with almost no architectural fidelity to the reference MUST NOT receive a high `multi_view_coherence` score (`<= 4.0`).

FIVE EVALUATION DIMENSIONS (strict 1.0 to 10.0 scale):
1. `compositional_fidelity`: Presence, relative proportion, and spatial placement of primary architectural and interior elements from the reference.
2. `spatial_interpretation`: Quality of 3D spatial understanding — room geometry, depth, scale, human-scale circulation, and plausible 3D inference of occluded areas.
3. `visual_architectural_similarity`: Material palette, color/texture fidelity, architectural detailing, per-object visual accuracy (penalizing heuristic substitutes and inaccurate objects), and lighting/atmosphere alignment with the reference within Minecraft's block palette.
4. `completeness`: Thoroughness of the entire interior across ALL walls, floors, ceilings, corners, and inferred rear/adjacent zones (no unfinished shells or missing walls/ceilings).
5. `multi_view_coherence`: Visual and structural 3D consistency across ALL rendered perspectives (tied to substantive reference-aligned geometry; heavily penalizes single-viewpoint facades and broken alternate views).

Respond ONLY with a valid JSON object matching this exact key order:
{
  "per_view_observations": [
    {"view_label": "<exact view label>", "observation": "<concise factual observation of what is present or broken in this view>"}
  ],
  "object_verifications": [
    {
      "reference_object": "<specific object or architectural element from the reference>",
      "candidate_representation": "<what blocks/entities/shapes the candidate actually used, or 'none'>",
      "verdict": "<accurate | heuristic_substitute | inaccurate | missing>",
      "notes": "<concise reason why it matches the reference, is a generic heuristic, is inaccurate, or is missing>"
    }
  ],
  "strengths": ["<short strings>"],
  "defects": ["<short strings>"],
  "detected_failure_modes": ["<optional tags from: single_viewpoint_facade, missing_back_wall, missing_ceiling, unfinished_interior, empty_box, missing_primary_elements, heuristic_or_inaccurate_objects, blocked_circulation, floating_or_broken_geometry>"],
  "compositional_fidelity": <float 1.0-10.0>,
  "spatial_interpretation": <float 1.0-10.0>,
  "visual_architectural_similarity": <float 1.0-10.0>,
  "completeness": <float 1.0-10.0>,
  "multi_view_coherence": <float 1.0-10.0>,
  "rationale": "<concise 2-4 sentence holistic summary covering all views and object-level accuracy>"
}
"""


def encode_image_data_url(path: Path, *, max_dim: int = 960) -> str:
    """Encode an image path as a bounded-resolution JPEG data URL for VLM inference."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the top-level JSON object from model output (tolerating code fences)."""
    raw = text.strip()
    if raw.startswith("```"):
        lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
        raw = "\n".join(lines).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in judge response: {raw[:300]}")
    return json.loads(raw[start : end + 1])


def format_candidate_view_labels(
    captures: list[dict[str, Any]],
) -> list[CandidateViewImage]:
    """Convert `RenderResult.captures` into explicitly labeled `CandidateViewImage` items."""
    out: list[CandidateViewImage] = []
    coverage_idx = 0
    for cap in captures:
        role = cap.get("role", "custom")
        if role == "interior_coverage":
            coverage_idx += 1
            label = f"INTERIOR COVERAGE VIEW {coverage_idx} ({cap['name']})"
        elif role in VIEW_ROLE_LABELS:
            label = f"{VIEW_ROLE_LABELS[role]} ({cap['name']})"
        else:
            label = str(cap["name"])
        out.append(
            CandidateViewImage(
                label=label,
                image_path=Path(cap["file"]),
                role=role,
            )
        )
    return out


def build_judge_messages(
    reference_image: Path,
    candidate_views: list[CandidateViewImage],
    *,
    verifier_private: VerifierPrivateContext | None = None,
    scene_metadata: dict[str, Any] | None = None,
    max_dim: int = 960,
) -> list[dict[str, Any]]:
    """Construct the multimodal system + user messages for holistic 5-axis judging."""
    system_parts = [HOLISTIC_JUDGE_SYSTEM_PROMPT]

    if verifier_private is not None:
        if verifier_private.architectural_characteristics:
            system_parts.append(
                "\nVerifier-private architectural characteristics of the reference interior:\n"
                + "\n".join(f"- {c}" for c in verifier_private.architectural_characteristics)
            )
        if verifier_private.evaluation_criteria:
            system_parts.append(
                "\nVerifier-private task-specific evaluation criteria:\n"
                + "\n".join(f"- {c}" for c in verifier_private.evaluation_criteria)
            )

    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": "REFERENCE (Primary architectural reference photograph):"},
        {
            "type": "image_url",
            "image_url": {"url": encode_image_data_url(reference_image, max_dim=max_dim)},
        },
    ]

    if verifier_private is not None and verifier_private.additional_perspective_paths:
        for idx, (extra_path, desc) in enumerate(
            zip(
                verifier_private.additional_perspective_paths,
                verifier_private.additional_perspective_descriptions,
            ),
            start=1,
        ):
            if extra_path.exists():
                user_content.append(
                    {
                        "type": "text",
                        "text": f"ADDITIONAL REFERENCE PERSPECTIVE {idx} ({desc}):",
                    }
                )
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image_data_url(extra_path, max_dim=max_dim)},
                    }
                )

    for view in candidate_views:
        user_content.append({"type": "text", "text": f"CANDIDATE — {view.label}:"})
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(view.image_path, max_dim=max_dim)},
            }
        )

    if scene_metadata:
        user_content.append(
            {
                "type": "text",
                "text": f"Trusted scene metadata (objective diagnostics only): {json.dumps(scene_metadata)}",
            }
        )

    user_content.append(
        {
            "type": "text",
            "text": (
                "Evaluate the candidate Minecraft 3D reconstruction HOLISTICALLY across ALL "
                "candidate perspectives above against the REFERENCE. Emit `per_view_observations` "
                "for every candidate view, pinpoint every individual reference object in "
                "`object_verifications` (judging whether the candidate used an accurate match, "
                "a generic heuristic substitute, an inaccurate representation, or omitted it), "
                "and list `defects` BEFORE the five numeric scores. Return ONLY the JSON object."
            ),
        }
    )

    return [
        {"role": "system", "content": "\n".join(system_parts)},
        {"role": "user", "content": user_content},
    ]


def load_openai_compatible_client(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    max_retries: int = 2,
) -> tuple[Any, str]:
    """Load an OpenAI-compatible client from arguments, env vars, or `~/.prime/config.json`."""
    from openai import OpenAI

    key = api_key or os.environ.get("PRIME_API_KEY") or os.environ.get("OPENAI_API_KEY")
    url = base_url or os.environ.get("PRIME_INFERENCE_URL") or DEFAULT_INFERENCE_URL

    if not key:
        cfg_path = Path.home() / ".prime" / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            key = cfg.get("api_key")
            url = base_url or cfg.get("inference_url") or url

    if not key:
        raise RuntimeError(
            "No API key found in api_key, $PRIME_API_KEY, $OPENAI_API_KEY, or ~/.prime/config.json"
        )
    return OpenAI(api_key=key, base_url=url, max_retries=max_retries), url


class HolisticMultimodalJudge:
    """Trusted multi-view multimodal judge exposing 5 individual holistic scores."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_JUDGE_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens

    def evaluate(
        self,
        reference_image: Path,
        candidate_views: list[CandidateViewImage],
        *,
        verifier_private: VerifierPrivateContext | None = None,
        scene_metadata: dict[str, Any] | None = None,
        client: Any | None = None,
    ) -> JudgeCallReport:
        """Run deterministic holistic 5-axis judging over all trusted evaluation renders."""
        if not candidate_views:
            raise ValueError("At least one rendered candidate view is required for judging.")

        messages = build_judge_messages(
            reference_image=reference_image,
            candidate_views=candidate_views,
            verifier_private=verifier_private,
            scene_metadata=scene_metadata,
        )

        if client is None:
            oai_client, endpoint = load_openai_compatible_client(
                api_key=self.api_key, base_url=self.base_url, max_retries=0
            )
        else:
            oai_client = client
            endpoint = self.base_url or "custom_client"

        t0 = time.perf_counter()
        resp = oai_client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            response_format={"type": "json_object"},
            messages=messages,
        )
        latency_s = round(time.perf_counter() - t0, 3)

        raw = resp.choices[0].message.content or ""
        parsed = extract_json_object(raw)
        validated = HolisticJudgeEvaluation.model_validate(parsed)

        usage: dict[str, int] | None = None
        if getattr(resp, "usage", None) is not None:
            usage = {
                "prompt_tokens": int(resp.usage.prompt_tokens),
                "completion_tokens": int(resp.usage.completion_tokens),
                "total_tokens": int(resp.usage.total_tokens),
            }

        return JudgeCallReport(
            judge_model=self.model,
            endpoint=endpoint,
            latency_s=latency_s,
            views_used=tuple(v.label for v in candidate_views),
            evaluation=validated,
            usage=usage,
        )
