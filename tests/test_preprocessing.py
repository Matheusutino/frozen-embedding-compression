import numpy as np
import pandas as pd
import pytest

from frozen_embedding_compression.datasets import REASONS, normalize_text, preprocess


def frame(rows):
    df = pd.DataFrame(rows, columns=["text", "label_name"])
    df["example_id"] = [f"t-{i}" for i in range(len(df))]
    df["group"] = None
    return df


ROWS = [
    ("good film", "a"),  # 0 kept
    ("good  film ", "a"),  # 1 duplicate after whitespace collapsing
    ("good film", "a"),  # 2 duplicate after NFKC
    ("Good film", "a"),  # 3 kept: case is not normalised
    ("same", "a"),  # 4-6 conflicting: every occurrence goes
    ("same", "b"),
    ("same ", "a"),
    (None, "a"),  # 7 missing text
    (" \t\n", "a"),  # 8 empty text
    ("no label", None),  # 9 missing label
    ("bad label", "zzz"),  # 10 invalid label
    (None, None),  # 11 two problems, counted once as missing text
    ("other", "b"),  # 12 kept
    ("x", "a"),  # 13 kept: its twin has an invalid label, so there is no conflict
    ("x", "zzz"),  # 14 invalid
]


def test_each_rule_and_exclusive_counts():
    clean, removed, s = preprocess(frame(ROWS), ["a", "b"])
    assert clean["example_id"].tolist() == ["t-0", "t-3", "t-12", "t-13"]
    assert s["n_missing_text"] == 2
    assert s["n_empty_text"] == 1
    assert s["n_missing_label"] == 1
    assert s["n_invalid_label"] == 2
    assert s["n_conflicting_removed"] == 3
    assert s["n_duplicates_removed"] == 2
    assert s["n_original"] == s["n_final"] + s["n_removed"] == len(ROWS)
    assert s["n_removed"] == sum(s[f"n_{r}"] for r in REASONS) == len(removed)


def test_original_text_is_preserved():
    clean, _, _ = preprocess(frame([("  Café ﬁn \n", "a"), ("b", "b")]), ["a", "b"])
    assert clean["text"][0] == "  Café ﬁn \n"


def test_normalize_text():
    assert normalize_text("café  x") == normalize_text("café x")


@pytest.mark.parametrize("seed", range(5))
def test_invariants_on_random_frames(seed):
    rng = np.random.default_rng(seed)
    texts = np.array(["a", "a ", "b", "c", "", "d", None], dtype=object)
    labels = np.array(["x", "y", "bad", None], dtype=object)
    rows = list(zip(rng.choice(texts, 60), rng.choice(labels, 60), strict=True))
    rows += [("only x", "x"), ("only y", "y")]
    clean, _, s = preprocess(frame(rows), ["x", "y"])
    assert s["n_original"] == s["n_final"] + s["n_removed"]
    assert not clean["text"].map(normalize_text).duplicated().any()
