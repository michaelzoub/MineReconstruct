"""Local regression tests for the benchmark adapter. No model or network calls."""
import base64
import json
from pathlib import Path
import shutil
import tomllib
from types import SimpleNamespace as Obj

import pytest

from mine_reconstruct import MineReconstructTaskset, MineReconstructTasksetConfig
from mine_reconstruct.config import fidelity_config
from mine_reconstruct.renderer import EvaluationSceneRenderer, RenderResult
from mine_reconstruct.reward import FIDELITY_WEIGHTS
from mine_reconstruct.tools import MineReconstructToolset
from mine_reconstruct.world import search_materials, validate_block_state, WorldConstraintError

ROOT = Path(__file__).resolve().parents[2]


def test_material_feedback_and_palette():
    for query in ("concrete", "couch", "beige carpet", "stone_wall", "minecraft:oak"):
        matches = search_materials(query)
        assert 0 < len(matches) <= 10
        for block in matches:
            validate_block_state(block)
    assert search_materials("concrete")[:2] == ["white_concrete", "gray_concrete"]
    assert search_materials("concrete_gray")[0] == "gray_concrete"
    assert search_materials("leaves_oak")[0] == "oak_leaves"
    with pytest.raises(WorldConstraintError, match="mc_place_entity"):
        validate_block_state("item_frame")
    with pytest.raises(WorldConstraintError, match="Build it from: oak_stairs"):
        validate_block_state("couch")
    config = fidelity_config().tools
    config.allowed_materials = ["white_wool"]
    tools = MineReconstructToolset(config)
    assert json.loads(tools.search_materials("couch"))["matches"] == ["white_wool"]
    assert tools.state.tool_calls == 1 and not tools.state.blocks
    assert "oak_stairs" not in tools.set_block(1, 1, 1, "couch")


def test_pilot_settings():
    env = tomllib.loads((ROOT / "rl/prime-fidelity.toml").read_text())["orchestrator"]["train"]["source"][0]["env"]
    config = fidelity_config()
    task = env["taskset"]["task"]
    assert task["fidelity_reward"] == config.fidelity_reward
    assert task["judge_model"] == config.judge_model
    for key in ("max_checkpoint_calls", "sandbox_timeout_s", "enable_preview"):
        assert task["tools"][key] == getattr(config.tools, key)


def test_benchmark_checkpoint_roundtrip(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "bench/scripts"))
    import run_benchmark as bench
    from mine_reconstruct import renderer

    monkeypatch.chdir(tmp_path)
    sample = ROOT / "env/rendering/samples/evaluation/01_main_interior.png"
    item = bench.load_eval_dataset()[0]
    task = next(MineReconstructTaskset(MineReconstructTasksetConfig(
        split="eval", task_ids=[item.task_id], num_samples=1, use_benchmark_bounds=True,
        task=fidelity_config(),
    )).load())
    def render(self, snapshot, shots, out_dir, **kwargs):
        out_dir.mkdir(parents=True, exist_ok=True)
        captures = []
        for shot in shots:
            path = (out_dir / (shot.name + ".png")).resolve()
            shutil.copyfile(sample, path)
            captures.append(dict(name=shot.name, role=shot.role, file=str(path)))
        return RenderResult("fixture", "", 0, captures, [])

    def judge(self, **kwargs):
        data = dict(individual_scores=dict.fromkeys(FIDELITY_WEIGHTS, 10),
                    evaluation=dict(detected_failure_modes=[], strengths=[], defects=[], per_view_observations=[], rationale=""))
        return Obj(usage=None, to_dict=lambda: data)

    def completion(client, req):
        msgs = req["messages"]
        assert msgs[0]["content"] == task.data.system_prompt
        assert msgs[1]["content"][0]["text"] == task.data.prompt[0].content[0].text
        assert msgs[1]["content"][1]["image_url"]["url"] == task.data.prompt[0].content[1].image_url.url
        names = {s["function"]["name"] for s in req["tools"]}
        assert {"mc_search_materials", "mc_render_checkpoint"} <= names
        if len(msgs) == 2:
            calls = [("fill", dict(x1=0,y1=0,z1=0,x2=3,y2=0,z2=3,block_state="stone")),
                     ("render_checkpoint", {})]
        else:
            assert json.loads(msgs[-2]["content"])["ok"]
            assert msgs[-1]["role"] == "user"
            url = msgs[-1]["content"][-1]["image_url"]["url"]
            assert base64.b64decode(url.split(",")[1]) == sample.read_bytes()
            calls = [("set_block", dict(x=1,y=1,z=1,block_state="stone")), ("submit", {})]
        msg = Obj(content="", tool_calls=[
            Obj(id=name, function=Obj(name="mc_" + name, arguments=json.dumps(args)))
            for name, args in calls])
        return Obj(usage=None, choices=[Obj(message=msg, finish_reason="tool_calls")])

    monkeypatch.setattr(bench, "load_openai_compatible_client", lambda: (None, "offline"))
    monkeypatch.setattr(bench, "call_chat_with_retry", completion)
    monkeypatch.setattr(EvaluationSceneRenderer, "render_shots", render)
    monkeypatch.setattr(renderer, "render_comparison_eval_vs_showcase",
                        lambda *args, **kwargs: Obj(comparison_sheet=tmp_path / "unused"))
    monkeypatch.setattr(bench.HolisticMultimodalJudge, "evaluate", judge)
    report = bench.run_single_rollout(model_id="offline", task=item, out_root=Path("out"),
        judge_model="offline", max_turns=2, max_checkpoints=4, sandbox_timeout_s=3,
        reasoning_effort=None, catalog={})
    assert not report["rollout"]["rollout_error"], report["rollout"]["rollout_error"]
    assert report["rollout"]["submitted_by_agent"]
    assert report["deterministic"]["block_count"] == 17
    assert report["rewards"]["reward_mode"] == "fidelity"
    assert report["rewards"]["hybrid_reward"]["total"] == pytest.approx(0.9)
    directory = Path("out") / report["artifacts"]["run_dir"]
    checkpoint = json.loads((directory / "trajectory.json").read_text())["turns"][0]["checkpoint_images"]
    assert bench.checkpoint_paths([(directory / checkpoint[0]).resolve()], directory) == checkpoint
