"""Seeded AISBench synthetic dataset.

AISBench's built-in ``SyntheticDataset`` uses ``torch.randint`` / ``np.random``
without seeding, so each run generates a different prompt for the same ISL.
This subclass reseeds immediately before generation.  The seed comes from the
dataset config's ``Seed`` key, or ``BENCH_SYNTHETIC_SEED`` (default 42), which
the load generator sets from ``loadgen.ais_bench.seed``.
"""

from __future__ import annotations

import os
import random

from ais_bench.benchmark.datasets import SyntheticDataset
from ais_bench.benchmark.registry import LOAD_DATASET


@LOAD_DATASET.register_module()
class SeededSyntheticDataset(SyntheticDataset):
    def load(self, config, **kwargs):
        seed = config.get("Seed")
        if seed is None:
            seed = os.environ.get("BENCH_SYNTHETIC_SEED", "42")
        seed = int(seed)

        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        # AISBench fills ``model_path`` only for its built-in SyntheticDataset
        # type.  Our subclass is not in that allow-list, so fall back to the
        # path exported by the load generator.
        if not kwargs.get("model_path"):
            kwargs["model_path"] = os.environ.get("BENCH_MODEL_PATH")
        if not kwargs.get("model_path"):
            raise RuntimeError(
                "SeededSyntheticDataset requires model_path or BENCH_MODEL_PATH"
            )
        return super().load(config, **kwargs)
