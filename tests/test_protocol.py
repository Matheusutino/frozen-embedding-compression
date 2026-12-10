"""Leakage checks: nothing about the test fold may influence fitting or selection."""

import numpy as np
import pytest

from frozen_embedding_compression import evaluation
from frozen_embedding_compression.evaluation import evaluate, fit_classifier, select_C
from frozen_embedding_compression.reducers import REDUCERS
from frozen_embedding_compression.splits import make_roles


@pytest.fixture
def roles(cfg, toy):
    return make_roles(toy[1], None, cfg)[:, 0]


def spy_on_fits(monkeypatch):
    """Record every array that reaches a reducer fit or a classifier fit."""
    seen = []
    original_reducer, original_clf = evaluation.fit_reducer, evaluation.fit_classifier

    def reducer(method, ratio, X, y, cfg):
        out = original_reducer(method, ratio, X, y, cfg)
        seen.append(("reducer", X.copy(), y.copy()))
        return out

    def classifier(Z, y, C, clf_cfg):
        seen.append(("classifier", Z.copy(), y.copy()))
        return original_clf(Z, y, C, clf_cfg)

    monkeypatch.setattr(evaluation, "fit_reducer", reducer)
    monkeypatch.setattr(evaluation, "fit_classifier", classifier)
    return seen


@pytest.mark.parametrize("method", REDUCERS)
def test_test_fold_never_reaches_a_fit(method, cfg, toy, roles, monkeypatch):
    """Replace the test fold with garbage: every fitted quantity must be bit-identical."""
    X, y = toy
    ratio = 1.0 if method == "original" else 0.5
    seen = spy_on_fits(monkeypatch)
    record, search, test, _ = evaluate(X, y, roles, method, ratio, cfg)
    clean_fits, n = list(seen), len(seen)

    X2, y2 = X.copy(), y.copy()
    X2[test] = np.random.default_rng(9).normal(size=X2[test].shape)
    y2[test] = (y2[test] + 1) % 3
    record2, search2, _, _ = evaluate(X2, y2, roles, method, ratio, cfg)

    assert n == 2 + len(cfg["classifier"]["C"]) + 1  # two reducer fits, one grid, one refit
    for (k1, a1, b1), (k2, a2, b2) in zip(clean_fits, seen[n:], strict=True):
        assert k1 == k2
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)
    assert record["selected_C"] == record2["selected_C"]
    assert [r["val_macro_f1"] for r in search] == [r["val_macro_f1"] for r in search2]


@pytest.mark.parametrize("method", ["pca", "pls"])
def test_inner_reducer_never_sees_validation(method, cfg, toy, roles, monkeypatch):
    X, y = toy
    seen = spy_on_fits(monkeypatch)
    evaluate(X, y, roles, method, 0.5, cfg)
    inner, outer = (s for s in seen if s[0] == "reducer")
    np.testing.assert_array_equal(inner[1], X[roles == "train"])
    np.testing.assert_array_equal(outer[1], X[roles != "test"])


def test_predictions_do_not_depend_on_test_labels(cfg, toy, roles):
    X, y = toy
    _, _, test, pred = evaluate(X, y, roles, "supervised_umap", 0.25, cfg)
    y2 = y.copy()
    y2[test] = np.random.default_rng(4).permutation(y2[test])
    np.testing.assert_array_equal(pred, evaluate(X, y2, roles, "supervised_umap", 0.25, cfg)[3])


def test_centering_uses_the_training_mean_only(cfg, toy):
    X, y = toy
    model, *_ = fit_classifier(X[:200], y[:200], 1.0, cfg["classifier"])
    np.testing.assert_allclose(model[0].mean_, X[:200].mean(axis=0), atol=1e-6)
    assert model[0].scale_ is None


def test_classifier_matches_the_specification(cfg, toy):
    assert cfg["classifier"]["C"] == [0.01, 0.1, 1.0, 10.0]
    model, *_ = fit_classifier(*toy, 0.1, cfg["classifier"])
    p = model[-1].get_params()
    assert (p["C"], p["solver"], p["max_iter"], p["class_weight"], p["l1_ratio"]) == (
        0.1, "lbfgs", 2000, None, 0.0,
    )  # fmt: skip


def test_ties_pick_the_smallest_C(cfg):
    X = np.array([[-5.0], [-4.0], [4.0], [5.0]] * 10, dtype=np.float32)
    y = np.array([0, 0, 1, 1] * 10)
    C, rows = select_C(X, y, X, y, 2, cfg["classifier"])
    assert C == 0.01 and sum(r["selected"] for r in rows) == 1


def test_non_convergence_is_reported(cfg, toy):
    *_, converged = fit_classifier(*toy, 10.0, {**cfg["classifier"], "max_iter": 1})
    assert not converged
