"""Training taskset entrypoint (loads the train split from env/data/train/)."""

from __future__ import annotations

from mine_reconstruct.config import fidelity_config
from mine_reconstruct import (
    MineReconstructTaskset,
    MineReconstructTasksetConfig,
)


def build_train_taskset(
    *,
    num_samples: int = 21,
    styles: list[str] | None = None,
    difficulties: list[str] | None = None,
) -> MineReconstructTaskset:
    """Return a MineReconstructTaskset configured for the train split."""
    config = MineReconstructTasksetConfig(
        split="train",
        num_samples=num_samples,
        use_benchmark_bounds=True,
        task=fidelity_config(),
        styles=styles,
        difficulties=difficulties,
    )
    return MineReconstructTaskset(config)
