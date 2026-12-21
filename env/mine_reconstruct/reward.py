"""Shared normalized MineReconstruct reward."""

from __future__ import annotations

from collections.abc import Mapping
import math

from .verifier import DeterministicVerificationResult

FIDELITY_WEIGHTS = {
    "spatial_interpretation": 0.25,
    "visual_architectural_similarity": 0.25,
    "compositional_fidelity": 0.1875,
    "completeness": 0.1875,
    "multi_view_coherence": 0.125,
}

WEIGHTS = {
    "visual": 0.55,
    "scaffold": 0.15,
    "reachable_coverage": 0.10,
    "valid_spawn": 0.10,
    "submission": 0.10,
}


def hybrid_reward(
    verification: DeterministicVerificationResult,
    *,
    submitted: bool,
    target_min_blocks: int,
    judge_scores: Mapping[str, float] | None,
    visual_required: bool = True,
    floor_area: int | None = None,
) -> dict[str, float | None]:
    """Return component scores and a total, or a missing total if judging failed."""
    result = verification
    eligible = 0 < result.block_count <= result.max_blocks
    visual = None
    if not eligible:
        visual = 0.0
    elif judge_scores and floor_area is not None:
        visual = sum(weight * min(1.0, max(0.0, (judge_scores[key] - 1.0) / 9.0))
                     for key, weight in FIDELITY_WEIGHTS.items())
    elif judge_scores:
        visual = (sum(judge_scores.values()) / len(judge_scores) - 1.0) / 9.0
    elif not visual_required:
        visual = 0.0
    scaffold = float(all((
        result.bounds_compliant,
        result.budget_compliant,
        result.schema_valid,
        result.multiblock_integrity_ok,
        result.support_integrity_ok,
    )))
    # A walkable shell should earn little navigation credit without matching the reference.
    nav_gate = scaffold * (visual or 0.0) if result.block_count >= target_min_blocks else 0.0
    components = {
        "visual": visual,
        "scaffold": scaffold,
        "reachable_coverage": nav_gate * result.navigability.reachable_coverage_ratio,
        "valid_spawn": nav_gate * float(result.navigability.spawn_valid),
        "submission": float(submitted),
    }
    violations = (
        sum(count for name, count in result.rollout_violations.items()
            if name != "program_constraint_error_count")
        # Program constraint failures appear in both the typed and program error counters.
        - result.rollout_violations.get("program_constraint_error_count", 0)
    )
    # The verifier emits at most one invalid state, incomplete pair or
    # unsupported placement per block. Charge these only through structure.
    defects = (len(result.invalid_block_states) + len(result.multiblock_issues)
               + len(result.support_issues))
    if floor_area is None:
        violations += result.out_of_bounds_count + defects
    penalty = min(0.20, 0.02 * violations)
    scale = min(1.0, result.block_count / max(1, target_min_blocks))
    total = None
    if not eligible:
        total = 0.0
    elif visual is not None and floor_area is not None:
        # Count distinct walkable interior columns. Saturate at 25% of the footprint
        # so a furnished room need not remove furniture to compete with an empty shell.
        nav = result.navigability
        columns = {(x, z) for x, _, z in nav.interior_nodes}
        interior = min(1.0, len(columns) / max(1, 0.25 * floor_area))
        structure = math.exp(-5.0 * defects / result.block_count)
        nav_gate = interior
        navigation = interior * (0.6 * nav.reachable_coverage_ratio + 0.4 * float(nav.spawn_valid))
        components.update(
            usable_interior=interior, structure=structure, navigation=navigation,
            valid_spawn=interior * float(nav.spawn_valid),
            reachable_coverage=interior * nav.reachable_coverage_ratio,
        )
        total = scale * visual * (0.80 + 0.10 * structure + 0.10 * navigation) * (1 - penalty)
    elif visual is not None:
        weighted = sum(
            WEIGHTS[name] * value for name, value in components.items() if value is not None
        )
        total = scale * min(1.0, max(0.0, weighted - penalty))
    return {
        **components, "violations": violations, "penalty": penalty,
        "navigation_gate": nav_gate, "scale": scale, "total": total,
    }
