"""Configuration models for the MineReconstruct Verifiers v1 environment."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
import verifiers.v1 as vf


class CameraPose(BaseModel):
    """Environment-owned 3D camera pose (position, look-at target, vertical FOV)."""

    pos: tuple[float, float, float]
    look_at: tuple[float, float, float]
    fov: float = Field(default=72.0, ge=30.0, le=110.0)


class BuildBounds(BaseModel):
    """Axis-aligned XYZ bounding box for scene construction."""

    min_x: int = 0
    max_x: int = 15
    min_y: int = 0
    max_y: int = 11
    min_z: int = 0
    max_z: int = 15

    def contains(self, x: int, y: int, z: int) -> bool:
        return (
            self.min_x <= x <= self.max_x
            and self.min_y <= y <= self.max_y
            and self.min_z <= z <= self.max_z
        )

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def length(self) -> int:
        return self.max_z - self.min_z + 1

    @property
    def volume(self) -> int:
        return self.width * self.height * self.length

    def default_spawn(self) -> tuple[int, int, int]:
        """Return a canonical interior spawn near the foreground (+Z) center."""
        cx = (self.min_x + self.max_x) // 2
        sy = self.min_y + 1
        sz = max(self.min_z + 1, self.max_z - 2)
        return (cx, sy, sz)

    def default_reference_camera(
        self, spawn: tuple[int, int, int] | None = None
    ) -> CameraPose:
        """Return the canonical reference-aligned camera anchored at task init."""
        sx, sy, sz = spawn or self.default_spawn()
        eye_y = min(float(self.max_y) - 1.2, float(sy) + 1.62)
        return CameraPose(
            pos=(sx + 0.5, round(eye_y, 3), sz + 0.5),
            look_at=(
                (self.min_x + self.max_x) / 2.0,
                round(float(sy) + 1.4, 3),
                float(self.min_z + 1),
            ),
            fov=72.0,
        )


class MineReconstructToolsetConfig(vf.ToolsetConfig):
    """Configuration for the minimal primitive construction toolset."""

    bounds: BuildBounds = Field(default_factory=BuildBounds)
    max_blocks: int = 4096
    max_entities: int = 128
    allowed_materials: list[str] | None = None
    spawn: tuple[int, int, int] | None = None
    canonical_reference_camera: CameraPose | None = None
    sandbox_timeout_s: float = 2.0
    enable_checkpoint_render: bool = True
    max_checkpoint_calls: int = 6
    enable_preview: bool = True
    max_preview_calls: int = 4
    max_views_per_preview: int = 2
    render_output_dir: str | None = None

    def resolved_spawn(self) -> tuple[int, int, int]:
        return self.spawn if self.spawn is not None else self.bounds.default_spawn()

    def resolved_reference_camera(self) -> CameraPose:
        if self.canonical_reference_camera is not None:
            return self.canonical_reference_camera
        return self.bounds.default_reference_camera(self.resolved_spawn())


class MineReconstructTaskConfig(vf.TaskConfig):
    """Per-task runtime configuration for MineReconstruct."""

    tools: MineReconstructToolsetConfig = Field(
        default_factory=MineReconstructToolsetConfig
    )
    max_tool_calls: int = 32
    fidelity_reward: bool = False
    mixed_curriculum: bool = False
    reward_output_dir: str | None = None
    judge_api_key_var: str | None = None
    judge_base_url: str | None = None
    judge_model: str = "google/gemma-4-31b-it"


class MineReconstructTasksetConfig(vf.TasksetConfig):
    """Load-time configuration for the MineReconstruct taskset."""

    split: Literal["eval", "train", "scaffold"] = "eval"
    num_samples: int = 33
    seed: int = 42
    task_ids: list[str] | None = None
    use_benchmark_bounds: bool = False
    styles: list[str] | None = None
    difficulties: list[str] | None = None
    render_mode: Literal["evaluation", "showcase"] = "evaluation"
    task: MineReconstructTaskConfig = Field(default_factory=MineReconstructTaskConfig)


def fidelity_config() -> MineReconstructTaskConfig:
    """Shared local defaults for comparisons with the hosted fidelity pilot."""
    return MineReconstructTaskConfig(
        fidelity_reward=True,
        tools=MineReconstructToolsetConfig(
            sandbox_timeout_s=3.0, max_checkpoint_calls=4, enable_preview=False,
        ),
    )
