"""Regressions for the hybrid reward and its multimodal inputs."""

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from verifiers.v1.harnesses.utils.mcp import mcp_content_to_chat_content

from mine_reconstruct import MineReconstructTaskset, MineReconstructTasksetConfig
from mine_reconstruct.reward import FIDELITY_WEIGHTS, hybrid_reward
from mine_reconstruct.state import MineReconstructState
from mine_reconstruct.verifier import verify_deterministic
from mine_reconstruct.world import VoxelWorld
from mine_reconstruct.tools import MineReconstructToolset
from mine_reconstruct.config import BuildBounds, MineReconstructToolsetConfig


def test_reward_bounds_penalties_and_navigation_gate():
    world = VoxelWorld(BuildBounds(), max_blocks=8)
    sx, sy, sz = world.spawn
    world.fill(sx - 1, sy - 1, sz, sx + 1, sy - 1, sz, "stone")
    result = verify_deterministic(world.freeze())
    result = replace(result, block_count=8, navigability=replace(
        result.navigability, reachable_coverage_ratio=1.0,
    ))

    def score(result, *, visual=10.0, submitted=False):
        return hybrid_reward(result, submitted=submitted, target_min_blocks=8,
                             judge_scores={"visual_axis": visual} if visual else None)

    assert score(result, submitted=True)["total"] == 1
    assert score(result)["total"] == pytest.approx(0.9)
    assert score(result, visual=1)["valid_spawn"] == 0
    assert score(result, visual=1)["reachable_coverage"] == 0
    assert score(replace(result, support_integrity_ok=False))["navigation_gate"] == 0
    tiny = score(replace(result, block_count=4))
    assert tiny["total"] == pytest.approx(0.35)
    assert tiny["navigation_gate"] == 0
    assert score(replace(result, block_count=0), visual=None)["total"] == 0
    assert score(replace(result, block_count=9), visual=None)["total"] == 0
    assert score(result, visual=None)["total"] is None
    violations = {"program_error_count": 1, "out_of_bounds_attempts": 1, "program_constraint_error_count": 1}
    assert score(replace(result, rollout_violations=violations))["penalty"] == 0.02
    assert score(replace(result, rollout_violations={"out_of_bounds_attempts": 40}))["penalty"] == 0.20


def test_tool_feedback_and_failed_reset_preserve_build():
    tools = MineReconstructToolset(MineReconstructToolsetConfig(sandbox_timeout_s=5))
    sx, sy, sz = tools.config.resolved_spawn()
    assert not json.loads(tools.inspect_world())["spawn_valid"]
    assert json.loads(tools.set_block(sx, sy - 1, sz, "stone"))["ok"]
    assert json.loads(tools.inspect_world())["spawn_valid"]
    invalid = json.loads(tools.set_block(sx, sy, sz, "oak_palnks"))
    assert invalid["error_kind"] == "invalid_material"
    assert "oak_planks" in invalid["error"]
    failure = json.loads(tools.run_program(
        'def build(world):\n    world.set_block(999, 0, 0, "stone")',
        reset_first=True,
    ))
    assert failure["rolled_back"] and failure["block_count"] == 1
    assert "line 2" in failure["error"]
    assert json.loads(tools.inspect_world())["spawn_valid"]
    empty = MineReconstructToolset(MineReconstructToolsetConfig())
    assert json.loads(empty.render_checkpoint())["error_kind"] == "empty_build"
    assert empty.state.checkpoint_calls == 0


def test_unfinished_multimodal_build_and_judge_failure(tmp_path, monkeypatch):
    from mine_reconstruct import taskset as module

    task = next(MineReconstructTaskset(MineReconstructTasksetConfig(
        split="train", num_samples=1,
        task={"reward_output_dir": str(tmp_path)},
    )).load())
    assert task.data.prompt[0].content[1].image_url.url.startswith("data:image/")
    sample = Path(__file__).parents[1] / "rendering/samples/evaluation/01_main_interior.png"

    def render(self, snapshot, portfolio, out_dir):
        assert not snapshot.submitted_by_agent
        return SimpleNamespace(errors=[], captures=[
            {"file": str(sample), "name": camera.name, "role": camera.role}
            for camera in portfolio.cameras
        ])

    def judge(self, *, reference_image, candidate_views, verifier_private, **kwargs):
        assert reference_image.is_file() and verifier_private is task.verifier_private
        assert candidate_views and all(view.image_path.is_file() for view in candidate_views)
        return SimpleNamespace(
            evaluation=SimpleNamespace(individual_scores=lambda: {"visual_axis": 8.0}),
            to_dict=lambda: {"usage": {"prompt_tokens": 12, "completion_tokens": 4}},
        )

    monkeypatch.setattr(module.EvaluationSceneRenderer, "render_portfolio", render)
    monkeypatch.setattr(module.HolisticMultimodalJudge, "evaluate", judge)
    state = MineReconstructState(blocks={"0,0,0": "minecraft:stone"}, frozen=True)
    trace = SimpleNamespace(id="offline", attempt=1, state=state, info={}, dropped=None,
                            model_dump_json=lambda: "{}")
    assert asyncio.run(task.reconstruction_reward(trace)) > 0
    assert trace.info["hybrid_reward"]["submission"] == 0
    assert (tmp_path / "offline/1/reconstruction.schem").exists()

    def judge_unavailable(*args, **kwargs):
        raise RuntimeError("test outage")

    monkeypatch.setattr(module.HolisticMultimodalJudge, "evaluate", judge_unavailable)
    trace.info = {}
    trace.attempt = 2
    with pytest.raises(RuntimeError, match="test outage"):
        asyncio.run(task.reconstruction_reward(trace))
    assert trace.dropped == "evaluation/judge"
    assert "hybrid_reward" not in trace.info

    content = MineReconstructToolset._render_feedback({"ok": True}, [{"file": str(sample)}])
    chat_content = mcp_content_to_chat_content(content)
    assert chat_content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_checkpoint_images_follow_all_tool_results():
    from mine_reconstruct.harness import _program_source, move_checkpoint_images

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    messages = [
        {"role": "assistant", "content": None},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "OK"}, image]},
        {"role": "tool", "tool_call_id": "b", "content": "other tool result"},
    ]
    move_checkpoint_images(messages)
    move_checkpoint_images(messages)
    assert [message["role"] for message in messages] == ["assistant", "tool", "tool", "user"]
    assert messages[1]["content"] == "OK"
    assert messages[-1]["content"][1:] == [image]
    compile(_program_source(), "<MineReconstruct harness>", "exec")


def test_fidelity_reward_ranks_interiors_without_submission_bonus():
    world = VoxelWorld(BuildBounds(), max_blocks=1000)
    world.fill(0, 0, 0, 7, 5, 7, "stone")
    solid = verify_deterministic(world.freeze())

    def score(result, visual, submitted=True):
        return hybrid_reward(result, submitted=submitted, target_min_blocks=100,
                             floor_area=64, judge_scores=dict.fromkeys(FIDELITY_WEIGHTS, visual)
                             if visual else None)["total"]

    assert score(solid, 1) == 0
    assert score(solid, 4) == score(solid, 4, False) == pytest.approx(0.90 / 3)
    assert score(solid, None) is None
    room = replace(solid, navigability=replace(
        solid.navigability, interior_nodes={(x, 1, z): 1.0 for x in range(4) for z in range(4)},
        spawn_valid=False, reachable_coverage_ratio=0.0))
    assert score(room, 1) == 0
    usable = replace(room, navigability=replace(room.navigability, spawn_valid=True,
                                              reachable_coverage_ratio=1.0))
    assert score(usable, 10) == pytest.approx(1.0)
    assert score(replace(usable, block_count=0), 10) == 0
    assert score(replace(usable, block_count=1001), 10) == 0
    assert score(replace(usable, block_count=50), 10) == pytest.approx(0.5)

    damaged = replace(usable, support_issues=["floating carpet"], support_integrity_ok=False)
    assert 0.99 < score(damaged, 10) < 1
    failed = replace(usable, rollout_violations={"program_error_count": 12})
    assert score(failed, 2) == pytest.approx(0.8 / 9)
    axes = dict.fromkeys(FIDELITY_WEIGHTS, 1)
    axes["spatial_interpretation"] = 10
    def evaluate(result):
        return hybrid_reward(result, submitted=False, target_min_blocks=100,
                             floor_area=64, judge_scores=axes)
    assert evaluate(usable)["total"] == pytest.approx(0.25)
    assert evaluate(replace(usable, block_count=0))["visual"] == 0


def test_floor_example_executes_in_sandbox():
    from inspect import getdoc
    from textwrap import dedent
    from mine_reconstruct.sandbox import run_program_atomic

    doc = getdoc(MineReconstructToolset.run_program)
    example = dedent(doc.split("photo):\n", 1)[1].split("On any error", 1)[0])
    world = VoxelWorld(BuildBounds(), max_blocks=4096)
    result = run_program_atomic(world, example, timeout_s=3.0)
    assert result.ok, result.error
    assert world.block_count == world.bounds.width * world.bounds.length
