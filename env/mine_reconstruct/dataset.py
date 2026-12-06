"""Held-out architectural reference dataset loader for MineReconstruct.

Strict trust boundary:
  - Agents receive ONLY a single consistent task prompt + the primary reference image.
  - Additional perspectives, architectural characteristics, and reference-specific
    evaluation criteria remain private to the trusted verifier / multimodal judge.
  - All 33 tasks under env/data/eval/ are held out from post-training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_EVAL_DIR = Path(__file__).resolve().parent.parent / "data" / "eval"
_PKG_EVAL_DIR = Path(__file__).resolve().parent / "_data" / "eval"
DEFAULT_EVAL_DIR = _REPO_EVAL_DIR if _REPO_EVAL_DIR.exists() else _PKG_EVAL_DIR

STANDARD_SYSTEM_PROMPT = (
    "You are an architectural 3D reconstruction agent. Your goal is to reconstruct "
    "the architectural interior shown in the reference photograph as an explorable, "
    "proportionally accurate 3D Minecraft interior within the given spatial bounds "
    "and block budget."
)

STANDARD_AGENT_PROMPT = (
    "Reconstruct the architectural interior shown in the provided reference photograph "
    "as a complete, explorable 3D Minecraft interior.\n\n"
    "Spatial constraints:\n"
    "- Build bounds: x in [{min_x}, {max_x}], y in [{min_y}, {max_y}], z in [{min_z}, {max_z}]\n"
    "- Maximum block budget: {max_blocks}\n\n"
    "Requirements:\n"
    "- Use `mc_run_program` (writing your own Python procedural helpers over fundamental "
    "`world.set_block`, `world.fill`, and `world.get_block` primitives), `mc_set_block`, "
    "and `mc_fill` to construct the scene.\n"
    "- Infer and construct the full 3D room geometry, including walls, floor, ceiling, "
    "architectural openings, circulation, lighting, and furniture.\n"
    "- Ensure the interior is physically navigable by a standard Minecraft player.\n"
    "- Avoid single-viewpoint facades; every perspective of the interior should be coherent and complete.\n"
    "- You may call `mc_render_checkpoint` to inspect your build from the environment's "
    "canonical reference camera before submitting.\n"
    "- Call `mc_submit` once your build is finalized (this irreversibly freezes the world)."
)


@dataclass(frozen=True)
class VerifierPrivateContext:
    """Private evaluation metadata exposed ONLY to the trusted verifier & multimodal judge."""

    style: str
    style_label: str
    difficulty: str
    room_type: str
    title: str
    primary_image_path: Path
    additional_perspective_paths: tuple[Path, ...]
    additional_perspective_descriptions: tuple[str, ...]
    architectural_characteristics: tuple[str, ...]
    evaluation_criteria: tuple[str, ...]


@dataclass(frozen=True)
class EvalInteriorTask:
    """Single curated held-out architectural interior reconstruction task."""

    task_id: str
    split: str
    held_out_from_training: bool
    primary_image_path: Path
    recommended_bounds: dict[str, int]
    provenance: dict[str, Any]
    verifier_private: VerifierPrivateContext

    def format_agent_prompt(
        self,
        min_x: int = 0,
        max_x: int | None = None,
        min_y: int = 0,
        max_y: int | None = None,
        min_z: int = 0,
        max_z: int | None = None,
        max_blocks: int = 4096,
    ) -> str:
        """Return the standardized agent prompt (identical wording across all interiors)."""
        hi_x = max_x if max_x is not None else self.recommended_bounds["width"] - 1
        hi_y = max_y if max_y is not None else self.recommended_bounds["height"] - 1
        hi_z = max_z if max_z is not None else self.recommended_bounds["length"] - 1
        return STANDARD_AGENT_PROMPT.format(
            min_x=min_x,
            max_x=hi_x,
            min_y=min_y,
            max_y=hi_y,
            min_z=min_z,
            max_z=hi_z,
            max_blocks=max_blocks,
        )

    def agent_payload(self, max_blocks: int = 4096) -> dict[str, Any]:
        """Return strictly agent-visible inputs (primary image + consistent prompt only)."""
        return {
            "task_id": self.task_id,
            "system_prompt": STANDARD_SYSTEM_PROMPT,
            "prompt": self.format_agent_prompt(max_blocks=max_blocks),
            "primary_image_path": str(self.primary_image_path),
            "recommended_bounds": dict(self.recommended_bounds),
        }


def load_eval_dataset(
    eval_dir: Path = DEFAULT_EVAL_DIR,
    *,
    styles: set[str] | None = None,
    difficulties: set[str] | None = None,
    for_training: bool = False,
) -> list[EvalInteriorTask]:
    """Load the 33 curated held-out architectural evaluation tasks."""
    if for_training:
        raise ValueError(
            "env/data/eval/ is a held-out evaluation split and MUST NOT be used for post-training."
        )
    manifest_path = eval_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Eval dataset manifest not found at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks: list[EvalInteriorTask] = []

    for entry in manifest["tasks"]:
        if styles and entry["style"] not in styles:
            continue
        if difficulties and entry["difficulty"] not in difficulties:
            continue
        task_path = eval_dir / entry["path"]
        raw = json.loads(task_path.read_text(encoding="utf-8"))
        if not raw.get("held_out_from_training", False):
            raise ValueError(f"Task {raw['task_id']} missing held_out_from_training=true guard")

        task_dir = task_path.parent
        primary_path = task_dir / raw["agent_visible"]["primary_image"]
        vp = raw["verifier_private"]
        extra_paths = tuple(task_dir / p["file"] for p in vp.get("additional_perspectives", []))
        extra_descs = tuple(p["view_description"] for p in vp.get("additional_perspectives", []))

        tasks.append(
            EvalInteriorTask(
                task_id=raw["task_id"],
                split=raw["split"],
                held_out_from_training=bool(raw["held_out_from_training"]),
                primary_image_path=primary_path,
                recommended_bounds=raw["agent_visible"]["recommended_bounds"],
                provenance=raw["provenance"],
                verifier_private=VerifierPrivateContext(
                    style=raw["style"],
                    style_label=raw["style_label"],
                    difficulty=raw["difficulty"],
                    room_type=raw["room_type"],
                    title=raw["title"],
                    primary_image_path=primary_path,
                    additional_perspective_paths=extra_paths,
                    additional_perspective_descriptions=extra_descs,
                    architectural_characteristics=tuple(vp["architectural_characteristics"]),
                    evaluation_criteria=tuple(vp["evaluation_criteria"]),
                ),
            )
        )
    return tasks
