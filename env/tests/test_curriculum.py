"""Model-free curriculum checks, including reconstruction from a worker's wire payload."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mine_reconstruct import MineReconstructTaskset, MineReconstructTasksetConfig
from mine_reconstruct import taskset as module
from mine_reconstruct.curriculum import references, target
from mine_reconstruct.dataset import load_eval_dataset
from mine_reconstruct.reward import FIDELITY_WEIGHTS
from mine_reconstruct.state import MineReconstructState
from mine_reconstruct.taskset import MineReconstructTask, MineReconstructTaskData

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def mixed():
    import tomllib
    cfg = tomllib.loads((ROOT / "rl/prime-curriculum.toml").read_text())
    orch = cfg["orchestrator"]
    source, = orch["train"]["source"]
    assert cfg["max_steps"] == 20 and orch["batch_size"] == 16 and orch["train"]["group_size"] == 4
    assert source["curriculum"]["sampler"]["type"] == "difficulty_pool"
    raw = source["env"]["taskset"]
    raw.pop("id")
    config = MineReconstructTasksetConfig.model_validate(raw)
    tasks = MineReconstructTaskset(config)
    assert tasks.bounded
    return config, list(tasks)


def worker(task, config):
    wire = task.data.model_dump_json()
    assert "target.json" not in wire and "evaluation_criteria" not in wire
    return MineReconstructTask(MineReconstructTaskData.model_validate_json(wire), config.task)


def test_finite_mixed_training_pool(mixed):
    config, tasks = mixed
    assert len({t.key for t in tasks}) == len(tasks) == 42
    assert sum(t.reference.synthetic for t in tasks) == 21
    assert not references().keys() & {x.task_id for x in load_eval_dataset()}
    def digest(path):
        return hashlib.sha256(path.read_bytes()).digest()
    images = {digest(t.reference.image) for t in tasks}
    assert len(images) == 42
    assert not images & {digest(x.primary_image_path) for x in load_eval_dataset()}
    for t in tasks:
        restored = worker(t, config)
        assert restored.key == t.key and restored.config.tools == t.config.tools
        assert restored.config.tools.bounds == t.reference.bounds
        assert restored.data.prompt[0].content[1].image_url.url.startswith("data:image/jpeg;")
    for changes in (dict(split="eval"), dict(num_samples=21), dict(use_benchmark_bounds=False)):
        with pytest.raises(ValueError):
            list(MineReconstructTaskset(config.model_copy(update=changes)))


def test_all_synthetic_gold_and_partial_scores(mixed, monkeypatch):
    config, tasks = mixed
    def unexpected(*args, **kwargs):
        pytest.fail("Synthetic scoring attempted to render or judge")
    monkeypatch.setattr(module, "HolisticMultimodalJudge", unexpected)
    monkeypatch.setattr(module, "EvaluationSceneRenderer", unexpected)
    for row in tasks:
        if not row.reference.synthetic:
            continue
        task = worker(row, config)
        gold = json.loads((row.reference.image.parent / "target.json").read_text())
        def score(blocks):
            trace = SimpleNamespace(state=MineReconstructState(blocks=blocks), info={})
            result = task._evaluate(trace)
            assert trace.info["reference_kind"] == "synthetic"
            return result
        floor = {p: v for p, v in gold.items() if p.split(",")[1] == "0"}
        exact = score(gold)
        assert 0 == score({}) < score(floor) < exact <= 1
        assert exact >= 0.94
        assert score(dict.fromkeys(gold, "minecraft:stone")) < exact


def test_photo_uses_private_judge_after_worker_restore(mixed, monkeypatch, tmp_path):
    config, tasks = mixed
    task = worker(next(t for t in tasks if not t.reference.synthetic), config)
    task.config = task.config.model_copy(update={"reward_output_dir": str(tmp_path), "judge_api_key_var": None})
    def render(self, snapshot, portfolio, out_dir):
        return SimpleNamespace(errors=[], captures=[
            dict(file=str(task.reference.image), name=c.name, role=c.role) for c in portfolio.cameras])
    def judge(self, *, reference_image, verifier_private, **kwargs):
        assert reference_image == task.reference.image
        assert verifier_private is task.reference.private and verifier_private is not None
        return SimpleNamespace(evaluation=SimpleNamespace(
            individual_scores=lambda: dict.fromkeys(FIDELITY_WEIGHTS, 6)), to_dict=lambda: {})
    monkeypatch.setattr(module.EvaluationSceneRenderer, "render_portfolio", render)
    monkeypatch.setattr(module.HolisticMultimodalJudge, "evaluate", judge)
    trace = SimpleNamespace(state=MineReconstructState(blocks={"1,0,1": "minecraft:stone"}),
                            info={}, id="local", attempt=1)
    assert 0 < task._evaluate(trace) < 1
    assert trace.info["reference_kind"] == "photograph"
    assert "structure" in trace.info["hybrid_reward"]
    with pytest.raises(ValueError):
        target(task.reference.key)
