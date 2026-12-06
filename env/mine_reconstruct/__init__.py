"""MineReconstruct Prime Intellect Verifiers v1 environment package.

Exposes the minimal primitive agent interface, trusted world snapshot/freeze,
Minecraft-accurate deterministic & BFS navigability verifier, trusted camera
planner, decoupled renderer, and 5-axis holistic multimodal judge.

NOTE: The unified shared evaluation pipeline and production RL reward weights
are intentionally deferred until Validation Gates 1-4 pass (see DESIGN.md §8).
"""

from .camera_planner import (
    PlannedCamera,
    PlannedCameraPortfolio,
    evaluate_camera_frustum,
    has_camera_clearance,
    plan_evaluation_cameras,
)
from .config import (
    BuildBounds,
    CameraPose,
    MineReconstructTaskConfig,
    MineReconstructTasksetConfig,
    MineReconstructToolsetConfig,
)
from .dataset import (
    EvalInteriorTask,
    VerifierPrivateContext,
    load_eval_dataset,
)
from .multimodal_judge import (
    CandidateViewImage,
    HolisticJudgeEvaluation,
    HolisticMultimodalJudge,
    JudgeCallReport,
    ViewObservation,
    build_judge_messages,
    format_candidate_view_labels,
)
from .renderer import (
    ComparisonRenderResult,
    ComparisonViewSpec,
    EvaluationSceneRenderer,
    RenderResult,
    RenderShotSpec,
    SceneRenderer,
    build_eval_vs_showcase_sheet,
    render_comparison_eval_vs_showcase,
)
from .sandbox import (
    BoundsView,
    PrimitiveWorldFacade,
    ProgramRunResult,
    SandboxViolation,
    run_program_atomic,
    static_check_program,
)
from .state import MineReconstructState
from .taskset import (
    MineReconstructTask,
    MineReconstructTaskData,
    MineReconstructTaskset,
    MineReconstructToolset,
)
from .verifier import (
    DeterministicVerificationResult,
    NavigabilityResult,
    block_collision_boxes,
    compute_navigability_bfs,
    verify_and_render_artifacts,
    verify_deterministic,
)
from .world import (
    VoxelWorld,
    WorldConstraintError,
    WorldFrozenError,
    WorldSnapshot,
    load_mc_1_20_4_schema,
    parse_block_state,
    validate_block_state,
)

__all__ = [
    "BoundsView",
    "BuildBounds",
    "CameraPose",
    "CandidateViewImage",
    "ComparisonRenderResult",
    "ComparisonViewSpec",
    "DeterministicVerificationResult",
    "EvalInteriorTask",
    "EvaluationSceneRenderer",
    "HolisticJudgeEvaluation",
    "HolisticMultimodalJudge",
    "JudgeCallReport",
    "MineReconstructState",
    "MineReconstructTask",
    "MineReconstructTaskConfig",
    "MineReconstructTaskData",
    "MineReconstructTaskset",
    "MineReconstructTasksetConfig",
    "MineReconstructToolset",
    "MineReconstructToolsetConfig",
    "NavigabilityResult",
    "PlannedCamera",
    "PlannedCameraPortfolio",
    "PrimitiveWorldFacade",
    "ProgramRunResult",
    "RenderResult",
    "RenderShotSpec",
    "SandboxViolation",
    "SceneRenderer",
    "VerifierPrivateContext",
    "ViewObservation",
    "VoxelWorld",
    "WorldConstraintError",
    "WorldFrozenError",
    "WorldSnapshot",
    "block_collision_boxes",
    "build_eval_vs_showcase_sheet",
    "build_judge_messages",
    "compute_navigability_bfs",
    "evaluate_camera_frustum",
    "format_candidate_view_labels",
    "has_camera_clearance",
    "load_eval_dataset",
    "load_mc_1_20_4_schema",
    "parse_block_state",
    "plan_evaluation_cameras",
    "render_comparison_eval_vs_showcase",
    "run_program_atomic",
    "static_check_program",
    "validate_block_state",
    "verify_and_render_artifacts",
    "verify_deterministic",
]
