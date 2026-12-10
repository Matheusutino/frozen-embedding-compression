import pytest

from frozen_embedding_compression import environment

environment.configure(1)  # before numpy is imported anywhere

import numpy as np  # noqa: E402

from frozen_embedding_compression.config import load_config  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config()
    cfg["paths"] = {k: tmp_path / k for k in cfg["paths"]}
    return cfg


@pytest.fixture(scope="session")
def toy():
    """Three noisy classes on the unit sphere, with fewer informative than total dimensions."""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], [120, 90, 60])
    X = rng.normal(size=(len(y), 32))
    X[:, :3] += 2.0 * np.eye(3)[y]
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    order = rng.permutation(len(y))
    return X[order].astype(np.float32), y[order]
