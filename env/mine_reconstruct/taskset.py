"""Prime Intellect Verifiers v1 Task & Taskset definitions for MineReconstruct.

The MCP tool server (`MineReconstructToolset`) lives separately in `tools.py`
so Verifiers spawns it cleanly as `python -m mine_reconstruct.tools`.

Design principles enforced here:
- Trusted environment control: irreversible world freeze on `submit` (or stop condition),
  environment-owned canonical spawn and reference camera pose.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path

import verifiers.v1 as vf

from .config import (
    BuildBounds,
    MineReconstructTaskConfig,
    MineReconstructTasksetConfig,
)
from .dataset import (
    STANDARD_SYSTEM_PROMPT,
    rollout_prompt,
    VerifierPrivateContext,
    load_eval_dataset,
    load_train_dataset,
)
from .curriculum import references, synthetic_reward
from .camera_planner import plan_evaluation_cameras
from .multimodal_judge import (
    HolisticMultimodalJudge,
    encode_image_data_url,
    format_candidate_view_labels,
)
from .renderer import EvaluationSceneRenderer
from .reward import hybrid_reward
from .verifier import verify_deterministic
from .state import MineReconstructState
from .tools import MineReconstructToolset
from .world import VoxelWorld, WorldSnapshot


class MineReconstructTaskData(vf.TaskData):
    """Task metadata for a single visual interior reconstruction episode.

    Only agent-visible fields (scene_id, primary_image_path, consistent prompt)
    are exposed to the agent; reference-specific criteria and additional
    perspectives remain private to the verifier through the dataset loaders.
    """

    scene_id: str
    primary_image_path: str | None = None
    reference_description: str = ""
    target_min_blocks: int = 4


class MineReconstructTask(
    vf.Task[MineReconstructTaskData, MineReconstructState, MineReconstructTaskConfig]
):
    """Verifiers v1 task with trusted snapshots and hybrid rewards."""

    def __init__(
        self,
        data: MineReconstructTaskData,
        config: MineReconstructTaskConfig | None = None,
        *,
        verifier_private: VerifierPrivateContext | None = None,
    ) -> None:
        # Workers reconstruct from wire data and the shared config, without calling load().
        # Resolve private assets and per-room constraints locally on both sides.
        self.reference = None
        if config is not None and config.mixed_curriculum:
            if not config.fidelity_reward:
                raise ValueError("Mixed curriculum requires photographic fidelity scoring")
            self.reference = ref = references()[data.scene_id]
            tools = config.tools.model_copy(update={
                "bounds": ref.bounds, "max_blocks": ref.budget, "spawn": ref.bounds.default_spawn(),
                "canonical_reference_camera": ref.camera,
            })
            config = config.model_copy(update={"tools": tools})
            verifier_private = ref.private
        super().__init__(data, config)
        self.verifier_private = verifier_private

    @classmethod
    def toolsets(cls, config: MineReconstructTaskConfig) -> list[vf.Toolset]:
        return [MineReconstructToolset(config.tools)]

    def freeze_snapshot(self, state: MineReconstructState) -> WorldSnapshot:
        """Environment-controlled world freeze creating an immutable WorldSnapshot."""
        world = VoxelWorld.from_state_blocks(
            state.blocks,
            bounds=self.config.tools.bounds,
            max_blocks=self.config.tools.max_blocks,
            max_entities=self.config.tools.max_entities,
            state_entities=state.entities,
            spawn=self.config.tools.resolved_spawn(),
            canonical_reference_camera=self.config.tools.resolved_reference_camera(),
            allowed_materials=self.config.tools.allowed_materials,
            violations={
                "out_of_bounds_attempts": state.out_of_bounds_attempts,
                "invalid_material_attempts": state.invalid_material_attempts,
                "budget_exceeded_attempts": state.budget_exceeded_attempts,
                "program_error_count": state.program_error_count,
                "program_constraint_error_count": state.program_constraint_error_count,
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
    async def reconstruction_reward(self, trace: vf.Trace) -> float:
        """Score the terminal world, including builds that never called submit."""
        try:
            return await asyncio.to_thread(self._evaluate, trace)
        finally:
            if self.config.reward_output_dir:
                out_dir = self._reward_directory(trace)
                (out_dir / "trajectory.json").write_text(trace.model_dump_json() + "\n")
                (out_dir / "world.json").write_text(trace.state.model_dump_json() + "\n")

    def _reward_directory(self, trace: vf.Trace) -> Path:
        root = Path(self.config.reward_output_dir or "outputs/rewards")
        out_dir = root / trace.id / str(trace.attempt)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _evaluate(self, trace: vf.Trace) -> float:
        phase = "verification"
        try:
            snapshot = self.freeze_snapshot(trace.state)
            verification = verify_deterministic(snapshot)
            trace.info["verification"] = verification.to_dict()
            if self.reference is not None and self.reference.synthetic:
                phase = "synthetic"
                components = synthetic_reward(self.reference.key, snapshot, verification)
                trace.info["reference_kind"] = "synthetic"
                trace.info["synthetic_reward"] = components
                return components["total"]
            image_path = self.reference.image if self.reference else self.data.primary_image_path
            has_reference = image_path is not None
            if has_reference:
                trace.info["reference_kind"] = "photograph"
            scores = None
            if 0 < snapshot.block_count <= snapshot.max_blocks and has_reference:
                phase = "render"
                out_dir = self._reward_directory(trace)
                snapshot.export_sponge_schem_v2(out_dir / "reconstruction.schem")
                if snapshot.entities:
                    (out_dir / "entities.json").write_text(json.dumps(snapshot.entities) + "\n")
                portfolio = plan_evaluation_cameras(snapshot, nav=verification.navigability)
                rendered = EvaluationSceneRenderer().render_portfolio(
                    snapshot, portfolio, out_dir=out_dir / "renders",
                )
                trace.info["renderer_messages"] = rendered.errors
                if len(rendered.captures) != len(portfolio.cameras):
                    raise RuntimeError("Renderer omitted a planned candidate view")
                phase = "judge"
                key_var = self.config.judge_api_key_var
                key = os.environ.get(key_var) if key_var else None
                if key_var and not key:
                    raise RuntimeError(f"Judge credential variable {key_var} is missing")
                report = HolisticMultimodalJudge(
                    model=self.config.judge_model, base_url=self.config.judge_base_url,
                    api_key=key, max_tokens=2048,
                ).evaluate(
                    reference_image=Path(image_path),
                    candidate_views=format_candidate_view_labels(rendered.captures),
                    verifier_private=self.verifier_private,
                    scene_metadata={
                        "block_count": snapshot.block_count,
                        "max_blocks": snapshot.max_blocks,
                        "valid_interior_cameras": portfolio.valid_interior_cameras,
                        **verification.navigability.to_metrics_dict(),
                    },
                )
                scores = report.evaluation.individual_scores()
                trace.info["judge"] = report.to_dict()
            components = hybrid_reward(
                verification,
                submitted=snapshot.submitted_by_agent,
                target_min_blocks=self.data.target_min_blocks,
                judge_scores=scores,
                visual_required=has_reference,
                floor_area=(snapshot.bounds.width * snapshot.bounds.length
                            if self.config.fidelity_reward else None),
            )
            trace.info["hybrid_reward"] = components
            total = components["total"]
            assert total is not None
            return float(total)
        except Exception as exc:
            trace.info["evaluation_failure"] = {"phase": phase, "type": type(exc).__name__}
            trace.dropped = f"evaluation/{phase}"
            raise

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
            - s.program_constraint_error_count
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
        if cfg.task.mixed_curriculum:
            if cfg.split != "train" or not cfg.use_benchmark_bounds:
                raise ValueError("Mixed curriculum requires train split and benchmark bounds")
            if cfg.styles or cfg.difficulties or cfg.task_ids or cfg.num_samples != len(references()):
                raise ValueError("Mixed curriculum requires the complete, unfiltered training pool")
            for idx, ref in enumerate(references().values()):
                prompt = rollout_prompt(ref.bounds, ref.budget, ref.bounds.default_spawn())
                data = MineReconstructTaskData(
                    idx=idx, id=ref.key, name=ref.key, scene_id=ref.key, target_min_blocks=8,
                    system_prompt=STANDARD_SYSTEM_PROMPT,
                    prompt=[{"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": encode_image_data_url(ref.image)}},
                    ]}],
                )
                yield MineReconstructTask(data, cfg.task)
            return
        if cfg.split in ("train", "eval"):
            load_dataset = load_train_dataset if cfg.split == "train" else load_eval_dataset
            items = load_dataset(
                styles=set(cfg.styles) if cfg.styles else None,
                difficulties=set(cfg.difficulties) if cfg.difficulties else None,
            )
            if cfg.task_ids is not None:
                by_id = {item.task_id: item for item in items}
                if len(set(cfg.task_ids)) != len(cfg.task_ids) or set(cfg.task_ids) - by_id.keys():
                    raise ValueError("Task IDs must be distinct and present in the selected manifest")
                if len(cfg.task_ids) > cfg.num_samples:
                    raise ValueError("num_samples cannot omit explicitly selected task IDs")
                items = [by_id[task_id] for task_id in cfg.task_ids]
            for idx, item in enumerate(items[: cfg.num_samples]):
                task_config = cfg.task
                if cfg.use_benchmark_bounds:
                    rec = item.recommended_bounds
                    bounds = BuildBounds(max_x=rec["width"] - 1, max_y=rec["height"] - 1, max_z=rec["length"] - 1)
                    task_config = cfg.task.model_copy(update={"tools": cfg.task.tools.model_copy(update={
                        "bounds": bounds, "max_blocks": max(4096, int(bounds.volume * 0.8)),
                    })})
                bounds = task_config.tools.bounds
                # Consistent agent prompt across all interiors; zero verifier-private leakage
                prompt = item.rollout_prompt(
                    bounds, task_config.tools.max_blocks, task_config.tools.resolved_spawn()
                )
                data = MineReconstructTaskData(
                    idx=idx,
                    id=item.task_id,
                    name=item.task_id,
                    scene_id=item.task_id,
                    primary_image_path=str(item.primary_image_path),
                    target_min_blocks=8,
                    system_prompt=STANDARD_SYSTEM_PROMPT,
                    prompt=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": encode_image_data_url(item.primary_image_path)},
                                },
                            ],
                        }
                    ],
                )
                yield MineReconstructTask(data, task_config, verifier_private=item.verifier_private)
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
