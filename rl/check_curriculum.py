"""Offline sampler smoke test with scripted rewards. Needs local Prime-RL and Verifiers."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as Obj
import tomllib

from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.orchestrator.curriculum.samplers.pool import DifficultyPoolSampler
from prime_rl.orchestrator.curriculum.gates.adv import AdvRangeGate


def check():
    raw = tomllib.loads(Path(__file__).with_name("prime-curriculum.toml").read_text())
    raw.pop("name")  # Hosted run label, not an RLConfig field
    source, = raw["orchestrator"]["train"]["source"]
    # Resolve the staged package locally without Hub access.
    source["env"]["taskset"]["id"] = "mine-reconstruct-training-pilot"
    from mine_reconstruct_training_pilot import MineReconstructTaskset

    config = RLConfig.model_validate(raw)
    source, = config.orchestrator.train.source
    tasks = list(MineReconstructTaskset(source.env.taskset))
    sampler = DifficultyPoolSampler(source.curriculum.sampler, tasks)
    gate = AdvRangeGate(source.curriculum.gates["nonconstant_reward"])
    assert len(tasks) == 42 and source.group_size == 4
    counts = Counter()
    draws = 0
    for step in range(1, config.max_steps + 1):
        if step == 11:
            restored = DifficultyPoolSampler(source.curriculum.sampler, tasks)
            restored.load_state_dict(sampler.state_dict())
            assert restored.state_dict() == sampler.state_dict()
            sampler = restored
        admitted = 0
        while admitted < config.orchestrator.batch_size:
            task = next(sampler)
            draws += 1
            mean = [0, 0.08, 0.25, 0.5, 0.85][draws % 5]
            offsets = [-0.03, -0.01, 0.01, 0.03] if mean else [0.0] * 4
            group = [Obj(ok=True, task=task, traces=[Obj(
                has_error=False, agent=Obj(trainable=True), num_turns=1, reward=mean + delta,
                info={"advantage": delta}, branch_advantages=None)]) for delta in offsets]
            sampler.observe(group)
            assert sampler.task_pool(task.key) == ["very_difficult", "very_difficult",
                "learning", "improving", "mastered"][draws % 5]
            assert gate.admit(group) == bool(mean)
            if mean:
                counts["synthetic" if task.reference.synthetic else "photograph"] += 1
                admitted += len(group)
    assert len(counts) == 2 and sum(counts.values()) == 80
    print("Simulated groups only:", counts, "rejected:", draws - sum(counts.values()))
    print(sampler.metrics())


if __name__ == "__main__":
    check()
