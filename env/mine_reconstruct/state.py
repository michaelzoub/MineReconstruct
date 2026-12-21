"""Rollout state tracked during an isolated MineReconstruct episode."""

from __future__ import annotations

from typing import Any

from pydantic import Field
import verifiers.v1 as vf


class MineReconstructState(vf.State):
    """Per-rollout isolated episode state published by the trusted toolset.

    Stores the canonical voxel map, decorative entities, irreversible freeze flag,
    and constraint violation counters. Evaluation cameras, deterministic verification,
    and multimodal judging run strictly post-freeze outside agent control.
    """

    blocks: dict[str, str] = Field(default_factory=dict)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: int = 0
    checkpoint_calls: int = 0
    preview_calls: int = 0
    out_of_bounds_attempts: int = 0
    invalid_material_attempts: int = 0
    budget_exceeded_attempts: int = 0
    program_error_count: int = 0
    program_constraint_error_count: int = 0
    post_freeze_mutation_attempts: int = 0
    frozen: bool = False
    submitted: bool = False
    submission_notes: str = ""
