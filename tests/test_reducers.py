import numpy as np
import pytest

from frozen_embedding_compression.reducers import REDUCERS, make_reducer, target_dim

METHODS = [m for m in REDUCERS if m != "original"]


def test_target_dims():
    assert [target_dim(384, r) for r in (0.75, 0.5, 0.25)] == [288, 192, 96]
    assert [target_dim(768, r) for r in (0.75, 0.5, 0.25)] == [576, 384, 192]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("ratio", [0.75, 0.5, 0.25])
def test_shape_dtype_and_determinism(method, ratio, cfg, toy):
    X, y = toy
    out = []
    for _ in range(2):
        r = make_reducer(method, X.shape[1], ratio, cfg)
        Z, Zt = r.fit_transform(X[:200], y[:200]), r.transform(X[200:])
        assert Z.shape == (200, 32 * ratio) and Zt.shape == (70, 32 * ratio)
        assert Z.dtype == Zt.dtype == np.float32
        assert np.isfinite(Z).all() and np.isfinite(Zt).all()
        out.append((Z, Zt))
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])
    assert all(s > 0 for s in r.sizes())


@pytest.mark.parametrize("method", ["random_selection", "gaussian_rp", "pca", "umap"])
def test_unsupervised_methods_ignore_labels(method, cfg, toy):
    X, y = toy
    a = make_reducer(method, 32, 0.5, cfg).fit_transform(X, y)
    b = make_reducer(method, 32, 0.5, cfg).fit_transform(X, y[::-1])
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("method", ["anova", "pls", "supervised_umap"])
def test_supervised_methods_use_labels(method, cfg, toy):
    X, y = toy
    shuffled = np.random.default_rng(3).permutation(y)
    a = make_reducer(method, 32, 0.25, cfg).fit_transform(X, y)
    b = make_reducer(method, 32, 0.25, cfg).fit_transform(X, shuffled)
    assert not np.array_equal(a, b)


def test_umap_variants_share_hyperparameters(cfg):
    assert cfg["methods"]["umap"]["params"] == cfg["methods"]["supervised_umap"]["params"]
    a, b = (make_reducer(m, 32, 0.5, cfg) for m in ("umap", "supervised_umap"))
    assert (a.k, a.seed, a.params) == (b.k, b.seed, b.params)


def test_random_selection_is_a_column_subset(cfg, toy):
    X, y = toy
    r = make_reducer("random_selection", 32, 0.25, cfg)
    Z = r.fit_transform(X, y)
    assert len(set(r.model)) == 8
    np.testing.assert_array_equal(Z, X[:, r.model])


def test_binary_pls(cfg, toy):
    X, y = toy
    assert make_reducer("pls", 32, 0.5, cfg).fit_transform(X, (y > 0).astype(int)).shape[1] == 16
