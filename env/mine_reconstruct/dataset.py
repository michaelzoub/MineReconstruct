"""Architectural reference dataset loaders for MineReconstruct.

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

_REPO_TRAIN_DIR = Path(__file__).resolve().parent.parent / "data" / "train"
_PKG_TRAIN_DIR = Path(__file__).resolve().parent / "_data" / "train"
DEFAULT_TRAIN_DIR = _REPO_TRAIN_DIR if _REPO_TRAIN_DIR.exists() else _PKG_TRAIN_DIR

STANDARD_SYSTEM_PROMPT = (
    "Rebuild the reference photograph as a complete, explorable 3D Minecraft interior. "
    "Match the room proportions, openings, furniture, materials and lighting from all sides."
)

STANDARD_AGENT_PROMPT = """Build the photographed room inside these inclusive bounds:
x in [{min_x}, {max_x}], y in [{min_y}, {max_y}], z in [{min_z}, {max_z}]. Budget: {max_blocks} blocks.

Start with a short mc_run_program call for the shell, then add furniture and details.
Each failed call rolls back its edits. Fix the reported error before continuing.
Use Minecraft 1.20.4 blocks. Check uncertain IDs with mc_search_materials.
Support carpets and lights. Keep paths clear. Use mc_render_checkpoint to inspect
the result and reserve a turn for mc_submit, which freezes the build."""


def rollout_prompt(bounds, max_blocks: int, spawn: tuple[int, int, int]) -> str:
    prompt = STANDARD_AGENT_PROMPT.format(
        min_x=bounds.min_x, max_x=bounds.max_x, min_y=bounds.min_y,
        max_y=bounds.max_y, min_z=bounds.min_z, max_z=bounds.max_z,
        max_blocks=max_blocks,
    )
    return (
        f"{prompt}\n\nEnvironment canonical spawn cell: {list(spawn)} (facing toward -Z). "
        "Keep solid floor beneath spawn and unobstructed 2-block headroom at spawn."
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
    """Single curated architectural interior reconstruction task."""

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

    def rollout_prompt(self, bounds, max_blocks: int, spawn: tuple[int, int, int]) -> str:
        return rollout_prompt(bounds, max_blocks, spawn)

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
    return _load_dataset(eval_dir, split="eval", styles=styles, difficulties=difficulties)


def load_train_dataset(
    train_dir: Path = DEFAULT_TRAIN_DIR,
    *,
    styles: set[str] | None = None,
    difficulties: set[str] | None = None,
) -> list[EvalInteriorTask]:
    """Load the training split from env/data/train/."""
    return _load_dataset(train_dir, split="train", styles=styles, difficulties=difficulties)


def _load_dataset(
    dataset_dir: Path,
    *,
    split: str,
    styles: set[str] | None,
    difficulties: set[str] | None,
) -> list[EvalInteriorTask]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{split} dataset manifest not found at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    held_out = split == "eval"
    if manifest.get("split") != split or manifest.get("held_out_from_training") is not held_out:
        raise ValueError(f"Invalid split or holdout marker in {manifest_path}")
    tasks: list[EvalInteriorTask] = []

    for entry in manifest["tasks"]:
        if styles and entry["style"] not in styles:
            continue
        if difficulties and entry["difficulty"] not in difficulties:
            continue
        task_path = dataset_dir / entry["path"]
        raw = json.loads(task_path.read_text(encoding="utf-8"))
        if raw.get("split") != split or raw.get("held_out_from_training") is not held_out:
            raise ValueError(f"Invalid split or holdout marker in {task_path}")

        task_dir = task_path.parent
        primary_path = task_dir / raw["agent_visible"]["primary_image"]
        vp = raw["verifier_private"]
        extra_paths = tuple(task_dir / p["file"] for p in vp.get("additional_perspectives", []))
        extra_descs = tuple(p["view_description"] for p in vp.get("additional_perspectives", []))

        tasks.append(
            EvalInteriorTask(
                task_id=raw["task_id"],
                split=raw["split"],
                held_out_from_training=held_out,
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
