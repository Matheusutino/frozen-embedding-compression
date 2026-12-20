"""Runner, resume, aggregation and CLI on synthetic data; no downloads."""

import numpy as np
import pandas as pd
import pytest

from frozen_embedding_compression import aggregate, cli, encoders, runner
from frozen_embedding_compression.config import load_config, write_json, write_parquet
from frozen_embedding_compression.datasets import fingerprint, processed_path

METHODS = ["original", "random_selection", "anova", "pca", "pls"]


@pytest.fixture
def bench(cfg, toy):
    """Two small datasets and one encoder already on disk."""
    X, y = toy
    cfg["methods"] = {m: cfg["methods"][m] for m in METHODS}
    cfg["datasets"] = {"d1": {}, "d2": {}}
    cfg["encoders"] = {"enc": {"revision": "r", "prompt": None}}
    for i, name in enumerate(cfg["datasets"]):
        df = pd.DataFrame(
            {
                "example_id": [f"{name}-{j}" for j in range(len(y))],
                "text": [f"text {j}" for j in range(len(y))],
                "label": y,
                "group": None,
            }
        )
        write_parquet(processed_path(cfg, name), df)
        npy, meta = encoders.embedding_paths(cfg, "enc", name)
        npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy, np.roll(X, i, axis=1))
        info = {"dataset_fingerprint": fingerprint(df), "revision": "r", "prompt": None}
        write_json(meta, {**info, "sha256": name})
    return cfg


def run(cfg, folds=(0, 1), ratios=(0.5, 0.25), methods=METHODS):
    return runner.run(cfg, ["d1", "d2"], ["enc"], list(methods), list(ratios), list(folds))


def records(cfg):
    return {p: p.stat().st_mtime_ns for p in cfg["paths"]["results"].rglob("record.json")}


def test_resume_and_invalidation(bench):
    assert run(bench, folds=[0]) == []
    first = records(bench)
    assert len(first) == 2 * (1 + 4 * 2)
    assert run(bench) == []
    second = records(bench)
    assert len(second) == 2 * len(first)
    assert all(second[p] == t for p, t in first.items())  # nothing recomputed

    victim = next(p for p in first if "pca_050" in str(p))
    victim.unlink()  # interrupted condition: predictions written, record missing
    run(bench)
    changed = {p for p, t in records(bench).items() if second.get(p) != t}
    assert changed == {victim}

    bench["methods"]["pls"]["params"] = {"scale": True}
    before = records(bench)
    run(bench)
    changed = {p for p, t in records(bench).items() if before[p] != t}
    assert changed and all("pls_" in str(p) for p in changed)


def test_failures_are_reported_and_retried(bench, monkeypatch):
    real = runner.evaluate

    def broken(X, y, roles, method, ratio, cfg):
        if method == "pca":
            raise ValueError("boom")
        return real(X, y, roles, method, ratio, cfg)

    monkeypatch.setattr(runner, "evaluate", broken)
    assert len(run(bench, folds=[0])) == 4
    monkeypatch.setattr(runner, "evaluate", real)
    assert run(bench, folds=[0]) == []


def test_missing_embeddings_fail_loudly(bench):
    encoders.embedding_paths(bench, "enc", "d1")[0].unlink()
    failures = run(bench, folds=[0])
    assert len(failures) == 1 and "fec embed" in failures[0][2]


def test_aggregation(bench):
    run(bench, folds=range(5))
    folds, summary = aggregate.aggregate(bench)
    original = folds[folds["method"] == "original"]
    assert (original["delta_macro_f1_pp"] == 0).all()
    assert (original["macro_f1_retention"] == 100).all()
    row = folds[folds["method"] == "pls"].iloc[0]
    assert row["delta_macro_f1_pp"] == pytest.approx(100 * (row["macro_f1"] - row["f1_original"]))
    assert (summary["n_folds"] == 5).all()
    group = folds[(folds["dataset"] == "d1") & (folds["method"] == "pca") & (folds["ratio"] == 0.5)]
    got = summary.query("dataset == 'd1' and method == 'pca' and ratio == 0.5").iloc[0]
    assert got["macro_f1_std"] == pytest.approx(np.std(group["macro_f1"], ddof=1))

    ranks = pd.read_csv(bench["paths"]["results"] / "rq2_supervision" / "average_rank.csv")
    assert ranks.groupby("ratio")["average_rank"].mean().to_numpy() == pytest.approx(2.5)
    predictions = pd.read_parquet(bench["paths"]["results"] / "tables" / "predictions.parquet")
    per_condition = predictions.groupby(["dataset", "method", "ratio"])["example_id"]
    assert (per_condition.nunique() == 270).all() and (per_condition.size() == 270).all()


def test_mixed_configurations_are_refused(bench):
    run(bench, folds=[0])
    bench["classifier"]["max_iter"] = 1000
    with pytest.raises(RuntimeError, match="different configuration"):
        aggregate.aggregate(bench)


def test_pareto():
    df = pd.DataFrame({"q": [0.9, 0.8, 0.7, 0.9], "c": [2, 1, 3, 4]})
    assert aggregate.pareto(df, "q", "c") == [True, True, False, False]


def test_full_run_needs_explicit_flag():
    with pytest.raises(SystemExit, match="--all"):
        cli.main(["run"])


def test_cli_rejects_unknown_values(cfg):
    args = cli.build_parser().parse_args(["run", "--methods", "lda"])
    with pytest.raises(SystemExit, match="unknown methods"):
        cli.choose(cfg, args, "methods")


def test_time_budget_stops_cleanly_and_resumes(bench):
    bench["deadline"] = 0  # already spent
    assert run(bench, folds=[0]) == []
    assert not records(bench)
    bench["deadline"] = None
    run(bench, folds=[0])
    assert len(records(bench)) == 18


def test_storage_option_moves_every_path(tmp_path):
    cfg = load_config(storage=tmp_path, encoder_threads=3)
    assert {p.parent for p in cfg["paths"].values()} == {tmp_path}
    assert cfg["threads"]["encoder"] == 3


def test_holm_adjusts_and_ignores_missing_tests():
    adjusted = aggregate.holm([0.01, np.nan, 0.04, 0.03])
    np.testing.assert_allclose(adjusted, [0.03, np.nan, 0.06, 0.06])
