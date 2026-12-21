"""Evaluation taskset entrypoint (loads held-out split from env/data/eval/)."""

from __future__ import annotations

from mine_reconstruct.config import fidelity_config
from mine_reconstruct import MineReconstructTaskset, MineReconstructTasksetConfig


def build_eval_taskset(
    *,
    num_samples: int = 33,
    styles: list[str] | None = None,
    difficulties: list[str] | None = None,
) -> MineReconstructTaskset:
    """Return a MineReconstructTaskset configured for the held-out eval split."""
    config = MineReconstructTasksetConfig(
        split="eval",
        num_samples=num_samples,
        use_benchmark_bounds=True,
        task=fidelity_config(),
        styles=styles,
        difficulties=difficulties,
    )
    return MineReconstructTaskset(config)
