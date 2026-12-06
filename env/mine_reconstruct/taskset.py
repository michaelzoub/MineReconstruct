"""Prime Intellect Verifiers v1 Taskset & minimal primitive MCP Toolset for MineReconstruct.

Design principles enforced here:
- Minimal, primitive agent interface (`run_program`, `set_block`, `fill`, `inspect_world`,
  `render_checkpoint`, optional bounded `render_preview`, `submit`). No high-level
  architectural macros (`hollow_box`, `build_room`, `place_furniture`, etc.).
- Trusted environment control: irreversible world freeze on `submit` (or stop condition),
  environment-owned canonical spawn and reference camera pose.
- Deferred shared evaluation pipeline: individual metrics are exposed, while production
  reward aggregation and weights remain intentionally deferred until Gates 1-4 pass.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import tempfile
from typing import Any

import verifiers.v1 as vf

from .config import (
    CameraPose,
    MineReconstructTaskConfig,
    MineReconstructTasksetConfig,
    MineReconstructToolsetConfig,
)
from .dataset import (
    STANDARD_SYSTEM_PROMPT,
    EvalInteriorTask,
    load_eval_dataset,
)
from .sandbox import run_program_atomic
from .state import MineReconstructState
from .world import (
    VoxelWorld,
    WorldConstraintError,
    WorldFrozenError,
    WorldSnapshot,
)


class MineReconstructTaskData(vf.TaskData):
    """Task metadata for a single visual interior reconstruction episode.

    Only agent-visible fields (scene_id, primary_image_path, consistent prompt)
    are exposed to the agent; reference-specific criteria and additional
    perspectives remain private to the verifier via `load_eval_dataset()`.
    """

    scene_id: str
    primary_image_path: str | None = None
    reference_description: str = ""
    target_min_blocks: int = 4


class MineReconstructToolset(
    vf.Toolset[MineReconstructToolsetConfig, MineReconstructState]
):
    """Minimal primitive MCP toolset backed by the trusted bounded VoxelWorld."""

    TOOL_PREFIX = "mc"

    def _load_world(self) -> VoxelWorld:
        return VoxelWorld.from_state_blocks(
            self.state.blocks,
            bounds=self.config.bounds,
            max_blocks=self.config.max_blocks,
            spawn=self.config.resolved_spawn(),
            canonical_reference_camera=self.config.resolved_reference_camera(),
            allowed_materials=self.config.allowed_materials,
            frozen=self.state.frozen,
            violations={
                "out_of_bounds_attempts": self.state.out_of_bounds_attempts,
                "invalid_material_attempts": self.state.invalid_material_attempts,
                "budget_exceeded_attempts": self.state.budget_exceeded_attempts,
                "program_error_count": self.state.program_error_count,
                "post_freeze_mutation_attempts": self.state.post_freeze_mutation_attempts,
            },
        )

    def _sync_state(self, world: VoxelWorld) -> None:
        self.state.blocks = world.to_state_blocks()
        self.state.frozen = world.frozen
        self.state.out_of_bounds_attempts = world.violations["out_of_bounds_attempts"]
        self.state.invalid_material_attempts = world.violations["invalid_material_attempts"]
        self.state.budget_exceeded_attempts = world.violations["budget_exceeded_attempts"]
        self.state.program_error_count = world.violations["program_error_count"]
        self.state.post_freeze_mutation_attempts = world.violations[
            "post_freeze_mutation_attempts"
        ]

    @vf.tool
    def run_program(self, code: str, reset_first: bool = False) -> str:
        """Execute an AST-allowlisted Python `def build(world):` inside an isolated killable worker.

        The `world` facade exposes ONLY fundamental voxel primitives:
        `world.set_block(x, y, z, state)`, `world.fill(x1, y1, z1, x2, y2, z2, state)`,
        `world.get_block(x, y, z)`, plus read-only metadata (`world.bounds`, `world.spawn`,
        `world.max_blocks`, `world.block_count`, `world.allowed_materials`).
        Write your own Python helper functions for walls, rooms, furniture, or symmetry.
        On any error or timeout, the world rolls back atomically.
        """
        self.state.tool_calls += 1
        world = self._load_world()
        try:
            res = run_program_atomic(
                world,
                code,
                reset_first=reset_first,
                timeout_s=self.config.sandbox_timeout_s,
            )
        except WorldFrozenError as exc:
            self._sync_state(world)
            return json.dumps({"ok": False, "error_kind": "world_frozen", "error": str(exc)})

        self._sync_state(world)
        if not res.ok:
            return json.dumps(
                {
                    "ok": False,
                    "error_kind": res.error_kind,
                    "error": res.error,
                    "rolled_back": True,
                    "block_count": res.total_blocks,
                }
            )
        return json.dumps(
            {
                "ok": True,
                "exec_ms": res.exec_ms,
                "wall_ms": res.wall_ms,
                "ops_count": res.ops_count,
                "block_count": res.total_blocks,
                "budget_remaining": self.config.max_blocks - res.total_blocks,
            }
        )

    @vf.tool
    def set_block(self, x: int, y: int, z: int, block_state: str) -> str:
        """Place or clear (`air`) a single Minecraft 1.20.4 voxel inside build bounds."""
        self.state.tool_calls += 1
        world = self._load_world()
        try:
            world.set_block(x, y, z, block_state)
        except (WorldFrozenError, WorldConstraintError) as exc:
            self._sync_state(world)
            return json.dumps({"ok": False, "error": str(exc)})
        self._sync_state(world)
        return json.dumps(
            {
                "ok": True,
                "block_count": world.block_count,
                "budget_remaining": self.config.max_blocks - world.block_count,
            }
        )

    @vf.tool
    def fill(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        block_state: str,
    ) -> str:
        """Fill an axis-aligned rectangular region with a single Minecraft 1.20.4 block state."""
        self.state.tool_calls += 1
        world = self._load_world()
        try:
            modified = world.fill(x1, y1, z1, x2, y2, z2, block_state)
        except (WorldFrozenError, WorldConstraintError) as exc:
            self._sync_state(world)
            return json.dumps({"ok": False, "error": str(exc)})
        self._sync_state(world)
        return json.dumps(
            {
                "ok": True,
                "cells_modified": modified,
                "block_count": world.block_count,
                "budget_remaining": self.config.max_blocks - world.block_count,
            }
        )

    @vf.tool
    def inspect_world(self, slice_y: int | None = None) -> str:
        """Return lightweight world summary (bounds, spawn, budget, materials, optional bounded Y slice)."""
        self.state.tool_calls += 1
        world = self._load_world()
        return json.dumps(world.summary(slice_y=slice_y))

    @vf.tool
    def render_checkpoint(self) -> str:
        """Render the environment-owned canonical reference-aligned camera pose for alignment check.

        The camera pose is controlled exclusively by the trusted environment (identical to the
        reference-aligned evaluation anchor) so the agent can verify orientation and framing
        without controlling evaluation cameras.
        """
        self.state.tool_calls += 1
        if not self.config.enable_checkpoint_render:
            return json.dumps(
                {"ok": False, "error": "render_checkpoint is disabled in this task configuration."}
            )
        if self.state.checkpoint_calls >= self.config.max_checkpoint_calls:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"render_checkpoint call limit ({self.config.max_checkpoint_calls}) reached.",
                }
            )
        self.state.checkpoint_calls += 1
        world = self._load_world()
        snapshot = world.freeze(notes="checkpoint_view", submitted_by_agent=False) if world.frozen else WorldSnapshot(
            blocks=world.blocks,
            bounds=world.bounds,
            spawn=world.spawn,
            canonical_reference_camera=world.canonical_reference_camera,
            max_blocks=world.max_blocks,
            allowed_materials=tuple(sorted(world.allowed_materials)) if world.allowed_materials is not None else None,
            violations=dict(world.violations),
        )
        cam = world.canonical_reference_camera
        try:
            from .renderer import EvaluationSceneRenderer, RenderShotSpec

            out_dir = (
                Path(self.config.render_output_dir) / f"checkpoint_{self.state.checkpoint_calls:02d}"
                if self.config.render_output_dir
                else Path(tempfile.mkdtemp(prefix="mr_checkpoint_"))
            )
            renderer = EvaluationSceneRenderer()
            result = renderer.render_shots(
                snapshot,
                shots=[
                    RenderShotSpec(
                        name="canonical_reference_checkpoint",
                        pos=cam.pos,
                        look_at=cam.look_at,
                        fov=cam.fov,
                        preset="perspective",
                        cutaway=False,
                    )
                ],
                out_dir=out_dir,
            )
            return json.dumps(
                {
                    "ok": True,
                    "checkpoint_call": self.state.checkpoint_calls,
                    "camera_owner": "trusted_environment",
                    "captures": result.captures,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "checkpoint_call": self.state.checkpoint_calls,
                    "camera_owner": "trusted_environment",
                    "error": f"Checkpoint render unavailable: {exc}",
                }
            )

    @vf.tool
    def render_preview(self, views: list[dict[str, Any]]) -> str:
        """Render a bounded number of agent-requested preview poses (anti-clipped, rate-limited)."""
        self.state.tool_calls += 1
        if not self.config.enable_preview:
            return json.dumps(
                {"ok": False, "error": "render_preview is disabled in this task configuration."}
            )
        if self.state.preview_calls >= self.config.max_preview_calls:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"render_preview call limit ({self.config.max_preview_calls}) reached.",
                }
            )
        if not views or len(views) > self.config.max_views_per_preview:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"Provide between 1 and {self.config.max_views_per_preview} preview views.",
                }
            )

        world = self._load_world()
        b = world.bounds
        validated_poses: list[CameraPose] = []
        for idx, raw_v in enumerate(views):
            try:
                pose = CameraPose(
                    pos=tuple(float(c) for c in raw_v["pos"]),  # type: ignore[arg-type]
                    look_at=tuple(float(c) for c in raw_v["look_at"]),  # type: ignore[arg-type]
                    fov=float(raw_v.get("fov", 72.0)),
                )
            except Exception as exc:  # noqa: BLE001
                return json.dumps(
                    {"ok": False, "error": f"Invalid view[{idx}] spec: {exc}"}
                )
            px, py, pz = pose.pos
            if not (
                b.min_x <= px <= b.max_x + 1
                and b.min_y <= py <= b.max_y + 1
                and b.min_z <= pz <= b.max_z + 1
            ):
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"view[{idx}] camera position {pose.pos} is outside build bounds.",
                    }
                )
            validated_poses.append(pose)

        self.state.preview_calls += 1
        snapshot = WorldSnapshot(
            blocks=world.blocks,
            bounds=world.bounds,
            spawn=world.spawn,
            canonical_reference_camera=world.canonical_reference_camera,
            max_blocks=world.max_blocks,
            allowed_materials=tuple(sorted(world.allowed_materials)) if world.allowed_materials is not None else None,
            violations=dict(world.violations),
        )
        try:
            from .camera_planner import has_camera_clearance
            from .renderer import EvaluationSceneRenderer, RenderShotSpec

            shots = []
            for idx, pose in enumerate(validated_poses, start=1):
                if not has_camera_clearance(snapshot, pose.pos, min_clearance=0.25):
                    return json.dumps(
                        {
                            "ok": False,
                            "error": f"view[{idx - 1}] camera {pose.pos} clips inside a solid block.",
                        }
                    )
                shots.append(
                    RenderShotSpec(
                        name=f"preview_{self.state.preview_calls:02d}_{idx:02d}",
                        pos=pose.pos,
                        look_at=pose.look_at,
                        fov=pose.fov,
                        preset="perspective",
                        cutaway=False,
                    )
                )
            out_dir = (
                Path(self.config.render_output_dir) / f"preview_{self.state.preview_calls:02d}"
                if self.config.render_output_dir
                else Path(tempfile.mkdtemp(prefix="mr_preview_"))
            )
            renderer = EvaluationSceneRenderer()
            result = renderer.render_shots(snapshot, shots=shots, out_dir=out_dir)
            return json.dumps(
                {
                    "ok": True,
                    "preview_call": self.state.preview_calls,
                    "captures": result.captures,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "preview_call": self.state.preview_calls,
                    "error": f"Preview render unavailable: {exc}",
                }
            )

    @vf.tool
    def submit(self, notes: str = "") -> str:
        """Irreversibly freeze the final world state and end the episode for trusted evaluation."""
        self.state.tool_calls += 1
        world = self._load_world()
        snapshot = world.freeze(notes=notes, submitted_by_agent=True)
        self._sync_state(world)
        self.state.submitted = True
        self.state.submission_notes = notes
        return json.dumps(
            {
                "ok": True,
                "submitted": True,
                "frozen": True,
                "block_count": snapshot.block_count,
                "notes": notes or "",
            }
        )


class MineReconstructTask(
    vf.Task[MineReconstructTaskData, MineReconstructState, MineReconstructTaskConfig]
):
    """Verifiers v1 Task with trusted freeze semantics and provisional scaffold hooks.

    NOTE (Deferred Shared Pipeline Policy):
    Production reward aggregation and weights are intentionally NOT committed yet;
    all individual metrics are exposed while Validation Gates 1-4 verify each
    evaluation component independently.
    """

    @classmethod
    def toolsets(cls, config: MineReconstructTaskConfig) -> list[vf.Toolset]:
        return [MineReconstructToolset(config.tools)]

    def freeze_snapshot(self, state: MineReconstructState) -> WorldSnapshot:
        """Environment-controlled world freeze creating an immutable WorldSnapshot."""
        world = VoxelWorld.from_state_blocks(
            state.blocks,
            bounds=self.config.tools.bounds,
            max_blocks=self.config.tools.max_blocks,
            spawn=self.config.tools.resolved_spawn(),
            canonical_reference_camera=self.config.tools.resolved_reference_camera(),
            allowed_materials=self.config.tools.allowed_materials,
            frozen=state.frozen,
            violations={
                "out_of_bounds_attempts": state.out_of_bounds_attempts,
                "invalid_material_attempts": state.invalid_material_attempts,
                "budget_exceeded_attempts": state.budget_exceeded_attempts,
                "program_error_count": state.program_error_count,
                "post_freeze_mutation_attempts": state.post_freeze_mutation_attempts,
            },
        )
        snapshot = world.freeze(
            notes=state.submission_notes,
            submitted_by_agent=state.submitted,
        )
        state.frozen = True
        return snapshot

    @vf.stop
    async def finished(self, trace: vf.Trace) -> bool:
        state: MineReconstructState = trace.state
        done = state.submitted or state.frozen or state.tool_calls >= self.config.max_tool_calls
        if done and not state.frozen:
            # Trusted environment freezes the world on stop condition even if agent never called submit
            state.frozen = True
        return done

    @vf.reward(weight=1.0)
    async def provisional_scaffold_compliance(self, trace: vf.Trace) -> float:
        """Provisional Phase-1 scaffold check (NOT a committed RL reward aggregator).

        Final shared evaluation pipeline and reward weights remain deferred until
        Validation Gates 1-4 complete.
        """
        state: MineReconstructState = trace.state
        if not state.submitted:
            return 0.0
        n_blocks = len(state.blocks)
        if n_blocks < self.data.target_min_blocks:
            return 0.25 * (n_blocks / max(1, self.data.target_min_blocks))
        if n_blocks > self.config.tools.max_blocks:
            return 0.0
        penalty = 0.1 * (
            state.out_of_bounds_attempts
            + state.invalid_material_attempts
            + state.budget_exceeded_attempts
            + state.post_freeze_mutation_attempts
        )
        return max(0.0, 1.0 - penalty)

    @vf.metric
    async def block_count(self, trace: vf.Trace) -> float:
        return float(len(trace.state.blocks))

    @vf.metric
    async def submitted(self, trace: vf.Trace) -> float:
        return float(trace.state.submitted)

    @vf.metric
    async def frozen(self, trace: vf.Trace) -> float:
        return float(trace.state.frozen)

    @vf.metric
    async def tool_calls(self, trace: vf.Trace) -> float:
        return float(trace.state.tool_calls)

    @vf.metric
    async def violation_attempts(self, trace: vf.Trace) -> float:
        s = trace.state
        return float(
            s.out_of_bounds_attempts
            + s.invalid_material_attempts
            + s.budget_exceeded_attempts
            + s.program_error_count
            + s.post_freeze_mutation_attempts
        )

    @vf.metric
    async def reachable_coverage_ratio(self, trace: vf.Trace) -> float:
        from .verifier import compute_navigability_bfs

        snapshot = self.freeze_snapshot(trace.state)
        return float(compute_navigability_bfs(snapshot).reachable_coverage_ratio)

    @vf.metric
    async def inaccessible_component_count(self, trace: vf.Trace) -> float:
        from .verifier import compute_navigability_bfs

        snapshot = self.freeze_snapshot(trace.state)
        return float(compute_navigability_bfs(snapshot).inaccessible_component_count)

    @vf.metric
    async def spawn_valid(self, trace: vf.Trace) -> float:
        from .verifier import compute_navigability_bfs

        snapshot = self.freeze_snapshot(trace.state)
        return float(compute_navigability_bfs(snapshot).spawn_valid)

    @vf.metric
    async def deterministic_schema_valid(self, trace: vf.Trace) -> float:
        from .verifier import verify_deterministic

        snapshot = self.freeze_snapshot(trace.state)
        return float(verify_deterministic(snapshot).schema_valid)

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free gold check verifying bounds, budget, and canonical anchor invariants."""
        bounds = self.config.tools.bounds
        spawn = self.config.tools.resolved_spawn()
        return (
            bounds.volume > 0
            and bounds.contains(*spawn)
            and self.config.tools.max_blocks >= self.data.target_min_blocks
        )


_SCAFFOLD_SCENES = [
    {
        "scene_id": "study-corner-001",
        "name": "Minimalist Oak Study Corner",
        "reference_description": (
            "A compact oak-plank floor study corner (at least 4x4) with a bookshelf "
            "against the north wall, a red carpet rug, and a hanging lantern."
        ),
        "target_min_blocks": 8,
    },
]


class MineReconstructTaskset(
    vf.Taskset[MineReconstructTask, MineReconstructTasksetConfig]
):
    """Verifiers v1 Taskset for MineReconstruct."""

    def load(self) -> Iterator[MineReconstructTask]:
        cfg = self.config
        if cfg.split == "eval":
            eval_tasks: list[EvalInteriorTask] = load_eval_dataset(
                styles=set(cfg.styles) if cfg.styles else None,
                difficulties=set(cfg.difficulties) if cfg.difficulties else None,
            )
            for idx, item in enumerate(eval_tasks[: cfg.num_samples]):
                bounds = cfg.task.tools.bounds
                # Consistent agent prompt across all interiors; zero verifier-private leakage
                prompt = item.format_agent_prompt(
                    min_x=bounds.min_x,
                    max_x=bounds.max_x,
                    min_y=bounds.min_y,
                    max_y=bounds.max_y,
                    min_z=bounds.min_z,
                    max_z=bounds.max_z,
                    max_blocks=cfg.task.tools.max_blocks,
                )
                data = MineReconstructTaskData(
                    idx=idx,
                    id=item.task_id,
                    name=item.task_id,
                    scene_id=item.task_id,
                    primary_image_path=str(item.primary_image_path),
                    target_min_blocks=8,
                    system_prompt=STANDARD_SYSTEM_PROMPT,
                    prompt=prompt,
                )
                yield MineReconstructTask(data, cfg.task)
            return

        for idx, scene in enumerate(_SCAFFOLD_SCENES[: cfg.num_samples]):
            bounds = cfg.task.tools.bounds
            prompt = (
                f"Scene ID: {scene['scene_id']}\n"
                f"Reference description: {scene['reference_description']}\n\n"
                f"Build bounds: x in [{bounds.min_x}, {bounds.max_x}], "
                f"y in [{bounds.min_y}, {bounds.max_y}], "
                f"z in [{bounds.min_z}, {bounds.max_z}]. "
                f"Maximum block budget: {cfg.task.tools.max_blocks}.\n"
                "Use `mc_run_program`, `mc_set_block`, and `mc_fill` to construct the scene, "
                "then call `mc_submit` when finished."
            )
            data = MineReconstructTaskData(
                idx=idx,
                id=scene["scene_id"],
                name=scene["name"],
                scene_id=scene["scene_id"],
                reference_description=scene["reference_description"],
                target_min_blocks=scene["target_min_blocks"],
                system_prompt=STANDARD_SYSTEM_PROMPT,
                prompt=prompt,
            )
            yield MineReconstructTask(data, cfg.task)


if __name__ == "__main__":
    MineReconstructToolset.run()
