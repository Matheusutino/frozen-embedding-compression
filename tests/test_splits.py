import numpy as np
import pandas as pd
import pytest

from frozen_embedding_compression.splits import check_roles, load_or_create, make_roles


@pytest.fixture
def labels():
    return np.random.default_rng(1).choice(3, size=1000, p=[0.6, 0.3, 0.1])


def test_fractions_and_stratification(cfg, labels):
    roles = make_roles(labels, None, cfg)
    for k in range(5):
        for role, fraction in (("train", 0.64), ("val", 0.16), ("test", 0.20)):
            mask = roles[:, k] == role
            assert mask.mean() == pytest.approx(fraction, abs=0.01)
            assert (labels[mask] == 2).mean() == pytest.approx((labels == 2).mean(), abs=0.01)


def test_deterministic(cfg, labels):
    assert (make_roles(labels, None, cfg) == make_roles(labels, None, cfg)).all()


def test_groups_never_cross_partitions(cfg, labels):
    groups = np.random.default_rng(2).integers(0, 200, size=1000).astype(str)
    roles = make_roles(labels, groups, cfg)
    for k in range(5):
        table = pd.crosstab(groups, roles[:, k]) > 0
        assert (table.sum(axis=1) == 1).all()


def test_check_detects_group_leak(cfg, labels):
    roles = make_roles(labels, None, cfg)
    with pytest.raises(AssertionError, match="group shared"):
        check_roles(roles, labels, np.repeat(np.arange(100), 10))


def test_stored_splits_are_protected(cfg, labels):
    df = pd.DataFrame({"example_id": [str(i) for i in range(1000)], "label": labels, "group": None})
    first, id1 = load_or_create(cfg, "toy", df)
    again, id2 = load_or_create(cfg, "toy", df)
    assert (first == again).all() and id1 == id2
    cfg["seed"] = 7
    with pytest.raises(RuntimeError, match="differs"):
        load_or_create(cfg, "toy", df)
