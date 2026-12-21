"""Minimal primitive MCP Toolset for MineReconstruct.

Served by Verifiers v1 as a standalone MCP subprocess (`python -m mine_reconstruct.tools`).

Design principles enforced here:
- Minimal, primitive agent interface (`run_program`, `set_block`, `fill`, `inspect_world`,
  `render_checkpoint`, optional bounded `render_preview`, `submit`). No high-level
  architectural macros (`hollow_box`, `build_room`, `place_furniture`, etc.).
- Trusted environment control: irreversible world freeze on `submit` and environment-owned
  canonical spawn and reference camera pose.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
from uuid import uuid4
from typing import Any

from mcp.types import ImageContent, TextContent
import verifiers.v1 as vf

from .config import CameraPose, MineReconstructToolsetConfig
from .sandbox import run_program_atomic
from .state import MineReconstructState
from .world import (
    VoxelWorld,
    search_materials,
    WorldConstraintError,
    WorldFrozenError,
)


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
            max_entities=self.config.max_entities,
            state_entities=self.state.entities,
            spawn=self.config.resolved_spawn(),
            canonical_reference_camera=self.config.resolved_reference_camera(),
            allowed_materials=self.config.allowed_materials,
            frozen=self.state.frozen,
            violations={
                "out_of_bounds_attempts": self.state.out_of_bounds_attempts,
                "invalid_material_attempts": self.state.invalid_material_attempts,
                "budget_exceeded_attempts": self.state.budget_exceeded_attempts,
                "program_error_count": self.state.program_error_count,
                "program_constraint_error_count": self.state.program_constraint_error_count,
                "post_freeze_mutation_attempts": self.state.post_freeze_mutation_attempts,
            },
        )

    def _sync_state(self, world: VoxelWorld) -> None:
        self.state.blocks = world.to_state_blocks()
        self.state.entities = world.to_state_entities()
        self.state.frozen = world.frozen
        self.state.out_of_bounds_attempts = world.violations["out_of_bounds_attempts"]
        self.state.invalid_material_attempts = world.violations["invalid_material_attempts"]
        self.state.budget_exceeded_attempts = world.violations["budget_exceeded_attempts"]
        self.state.program_error_count = world.violations["program_error_count"]
        self.state.program_constraint_error_count = world.violations["program_constraint_error_count"]
        self.state.post_freeze_mutation_attempts = world.violations[
            "post_freeze_mutation_attempts"
        ]

    def _edit_error(self, world: VoxelWorld, exc: WorldFrozenError | WorldConstraintError) -> str:
        self._sync_state(world)
        return json.dumps({
            "ok": False,
            "error_kind": exc.kind if isinstance(exc, WorldConstraintError) else "world_frozen",
            "error": str(exc),
            "block_count": world.block_count,
            "budget_remaining": world.max_blocks - world.block_count,
        })

    def _render_directory(self, label: str) -> Path:
        if self.config.render_output_dir:
            return Path(self.config.render_output_dir) / f"{label}_{uuid4().hex}"
        return Path(tempfile.mkdtemp(prefix=f"mr_{label}_"))

    @staticmethod
    def _render_feedback(metadata: dict, captures: list[dict]) -> list[TextContent | ImageContent]:
        return [
            TextContent(type="text", text=json.dumps(metadata)),
            *[
                ImageContent(
                    type="image",
                    data=base64.b64encode(Path(capture["file"]).read_bytes()).decode("ascii"),
                    mimeType="image/png",
                )
                for capture in captures
            ],
        ]

    @vf.tool
    def run_program(self, code: str, reset_first: bool = False) -> str:
        """Execute an AST-allowlisted Python `def build(world):` inside an isolated killable worker.

        The `world` facade exposes ONLY fundamental voxel primitives:
        `world.set_block(x, y, z, state)`, `world.fill(x1, y1, z1, x2, y2, z2, state)`,
        `world.get_block(x, y, z)`, plus read-only metadata (`world.bounds`, `world.spawn`,
        `world.max_blocks`, `world.block_count`, `world.allowed_materials`).
        Define build(world) without calling it. Use valid Python, no imports.
        math is provided. print output is discarded. Use b.min_x through b.max_x
        (likewise y and z), never b["min_x"]. Both endpoints are inclusive.
        Common IDs: white_concrete, smooth_quartz, oak_planks, glass, oak_stairs,
        oak_slab, white_carpet, sea_lantern. Check uncertain IDs with mc_search_materials.
        Build furniture from blocks (e.g. stairs and wool for a couch).
        Example floor (choose materials to match the photo):

            def build(world):
                b = world.bounds
                world.fill(b.min_x, b.min_y, b.min_z, b.max_x, b.min_y, b.max_z, "oak_planks")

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
            return self._edit_error(world, exc)

        self._sync_state(world)
        if not res.ok:
            return json.dumps(
                {
                    "ok": False,
                    "error_kind": res.error_kind,
                    "error": res.error,
                    "rolled_back": True,
                    "block_count": res.total_blocks,
                    "entity_count": res.total_entities,
                    "budget_remaining": world.max_blocks - res.total_blocks,
                    "progress": "Previous blocks and entities preserved. Retry with a corrected edit.",
                }
            )
        return json.dumps(
            {
                "ok": True,
                "exec_ms": res.exec_ms,
                "wall_ms": res.wall_ms,
                "ops_count": res.ops_count,
                **world.spawn_status(),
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
            return self._edit_error(world, exc)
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
            return self._edit_error(world, exc)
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
    def place_entity(
        self,
        entity_type: str,
        x: float,
        y: float,
        z: float,
        facing: str = "north",
        properties: dict[str, Any] | None = None,
    ) -> str:
        """Place a static decorative Minecraft 1.20.4 entity inside build bounds.

        Supported entity_types: `painting`, `item_frame`, `glow_item_frame`,
        `armor_stand`, `block_display`, `item_display`, `text_display`.
        """
        self.state.tool_calls += 1
        world = self._load_world()
        try:
            entity = world.place_entity(
                entity_type, x, y, z, facing=facing, properties=properties
            )
        except (WorldFrozenError, WorldConstraintError) as exc:
            return self._edit_error(world, exc)
        self._sync_state(world)
        return json.dumps(
            {
                "ok": True,
                "entity": entity,
                "entity_count": world.entity_count,
                "entity_budget_remaining": self.config.max_entities - world.entity_count,
            }
        )

    @vf.tool
    def search_materials(self, query: str) -> str:
        """Find up to ten valid block IDs by name, fragment or furniture type."""
        self.state.tool_calls += 1
        return json.dumps({"matches": search_materials(query, allowed_materials=self.config.allowed_materials)})

    @vf.tool
    def inspect_world(self, slice_y: int | None = None) -> str:
        """Return lightweight world summary (bounds, spawn, budget, materials, optional bounded Y slice)."""
        self.state.tool_calls += 1
        world = self._load_world()
        return json.dumps(world.summary(slice_y=slice_y))

    @vf.tool
    def render_checkpoint(self) -> str | list[TextContent | ImageContent]:
        """Render the environment-owned canonical reference-aligned camera pose for alignment check.

        The camera pose is controlled exclusively by the trusted environment (identical to the
        reference-aligned evaluation anchor) so the agent can verify orientation and framing
        without controlling evaluation cameras.
        """
        self.last_checkpoint_files = []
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
        world = self._load_world()
        if not world.block_count:
            return json.dumps({
                "ok": False,
                "error_kind": "empty_build",
                "error": "Place blocks before requesting a checkpoint.",
                **world.spawn_status(),
            })
        self.state.checkpoint_calls += 1
        snapshot = world.snapshot(notes="checkpoint_view")
        cam = world.canonical_reference_camera
        try:
            from .renderer import EvaluationSceneRenderer, RenderShotSpec

            out_dir = self._render_directory(f"checkpoint_{self.state.checkpoint_calls:02d}")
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
            if not result.captures:
                raise RuntimeError("Renderer returned no checkpoint image.")
            feedback = self._render_feedback({
                "ok": True,
                "checkpoint_call": self.state.checkpoint_calls,
                "checkpoints_remaining": self.config.max_checkpoint_calls - self.state.checkpoint_calls,
                "camera_owner": "trusted_environment",
                "rendered": [capture["name"] for capture in result.captures],
                **world.spawn_status(),
            }, result.captures)
            # Local artifact metadata only. Never include filesystem paths in the model input.
            self.last_checkpoint_files = [Path(cap["file"]) for cap in result.captures]
            return feedback
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "checkpoint_call": self.state.checkpoint_calls,
                    "camera_owner": "trusted_environment",
                    "error_kind": "render_unavailable",
                    "error": f"Checkpoint render unavailable: {exc}",
                }
            )

    @vf.tool
    def render_preview(self, views: list[dict[str, Any]]) -> str | list[TextContent | ImageContent]:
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
                return json.dumps({"ok": False, "error": f"Invalid view[{idx}] spec: {exc}"})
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
        snapshot = world.snapshot()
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
            if not world.block_count:
                return json.dumps({"ok": False, "error_kind": "empty_build", "error": "Place blocks before requesting a preview."})
            out_dir = self._render_directory(f"preview_{self.state.preview_calls:02d}")
            renderer = EvaluationSceneRenderer()
            result = renderer.render_shots(snapshot, shots=shots, out_dir=out_dir)
            if len(result.captures) != len(shots):
                raise RuntimeError("Renderer did not return every requested preview.")
            return self._render_feedback({
                "ok": True,
                "preview_call": self.state.preview_calls,
                "rendered": [capture["name"] for capture in result.captures],
                **world.spawn_status(),
            }, result.captures)
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {
                    "ok": False,
                    "preview_call": self.state.preview_calls,
                    "error_kind": "render_unavailable",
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
                **world.spawn_status(),
            }
        )


if __name__ == "__main__":
    MineReconstructToolset.run()
