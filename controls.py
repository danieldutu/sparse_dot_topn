"""Deterministic controls without cancellation. Each multiplication uses positive float32 data."""

import numpy as np
from scipy.sparse import csr_matrix


def suite():
    rng = np.random.default_rng(20261212)

    def draw(m, n, d):
        idx = rng.integers(0, n, (m, d), dtype=np.int32)
        data = rng.integers(1, 5, idx.size).astype(np.float32)
        return csr_matrix(
            (data, idx.ravel(), np.arange(m + 1, dtype=np.int32) * d), shape=(m, n)
        )

    for label, m, da, db in [
        ("short", 32768, 2, 2),
        ("medium", 8192, 8, 16),
        ("long", 2048, 16, 128),
    ]:
        yield label, draw(m, 512, da), draw(512, 2048, db)
