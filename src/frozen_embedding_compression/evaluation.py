"""Nested evaluation of one condition: dataset x encoder x method x ratio x outer fold."""

import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .reducers import make_reducer
from .splits import TEST, TRAIN, VAL


def timed(fn, *args):
    start = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - start


def timed_median(fn, arg, timing):
    """Run a deterministic call repeatedly while it is cheap; return (output, median seconds)."""
    out, seconds = timed(fn, arg)
    samples = [seconds]
    while len(samples) < timing["max_repeats"] and sum(samples) < timing["repeat_budget_seconds"]:
        samples.append(timed(fn, arg)[1])
    return out, float(np.median(samples))


def macro_f1(y_true, y_pred, n_classes):
    return f1_score(y_true, y_pred, labels=range(n_classes), average="macro", zero_division=0)


def fit_classifier(Z, y, C, clf_cfg):
    """Centre on the training mean, then L2 logistic regression.

    Returns (pipeline, seconds, n_iter, converged).
    """
    params = {k: clf_cfg[k] for k in ("solver", "l1_ratio", "max_iter", "tol", "class_weight")}
    model = make_pipeline(StandardScaler(with_std=False), LogisticRegression(C=C, **params))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, seconds = timed(model.fit, Z, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, seconds, int(np.max(model[-1].n_iter_)), converged


def fit_reducer(method, ratio, X, y, cfg):
    """Returns (reducer, reduced X, fit seconds, distinct warning messages)."""
    reducer = make_reducer(method, X.shape[1], ratio, cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Z, seconds = timed(reducer.fit_transform, X, y)
    messages = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught})
    if Z.shape != (len(X), reducer.k) or not np.isfinite(Z).all():
        raise ValueError(f"{method}: bad output, shape {Z.shape}, expected k={reducer.k}")
    return reducer, Z, seconds, messages


def select_C(Z_train, y_train, Z_val, y_val, n_classes, clf_cfg):
    """Grid over C on one fixed representation. Ties go to the smallest (most regularised) C."""
    rows = []
    for C in sorted(clf_cfg["C"]):
        model, seconds, n_iter, converged = fit_classifier(Z_train, y_train, C, clf_cfg)
        pred = model.predict(Z_val)
        rows.append(
            {
                "C": C,
                "val_macro_f1": macro_f1(y_val, pred, n_classes),
                "val_accuracy": accuracy_score(y_val, pred),
                "fit_seconds": seconds,
                "n_iter": n_iter,
                "converged": converged,
            }
        )
    best = max(rows, key=lambda r: r["val_macro_f1"])  # max() keeps the first maximum
    for r in rows:
        r["selected"] = r is best
    return best["C"], rows


def evaluate(X, y, roles, method, ratio, cfg):
    """Steps a-g of the protocol. Returns (record, C-search rows, test indices, predictions)."""
    n_classes, clf_cfg, timing = int(y.max()) + 1, cfg["classifier"], cfg["timing"]
    train, val, test = (np.flatnonzero(roles == r) for r in (TRAIN, VAL, TEST))
    dev = np.flatnonzero(roles != TEST)

    # a-d: the reducer sees inner-train only; C is chosen on validation.
    reducer, Z_train, inner_fit_s, inner_msgs = fit_reducer(method, ratio, X[train], y[train], cfg)
    Z_val = reducer.transform(X[val])
    C, search = select_C(Z_train, y[train], Z_val, y[val], n_classes, clf_cfg)
    del reducer, Z_train, Z_val

    # e-f: refit on the whole development set with the selected C.
    reducer, Z_dev, fit_s, msgs = fit_reducer(method, ratio, X[dev], y[dev], cfg)
    model, clf_fit_s, n_iter, converged = fit_classifier(Z_dev, y[dev], C, clf_cfg)

    # g: first and only use of the test fold.
    Z_test, transform_s = timed_median(reducer.transform, X[test], timing)
    pred, predict_s = timed_median(model.predict, Z_test, timing)
    pickled_bytes, float32_bytes = reducer.sizes()

    record = {
        "macro_f1": macro_f1(y[test], pred, n_classes),
        "accuracy": accuracy_score(y[test], pred),
        "selected_C": C,
        "C_at_grid_edge": C in (min(clf_cfg["C"]), max(clf_cfg["C"])),
        "n_train": len(train),
        "n_val": len(val),
        "n_dev": len(dev),
        "n_test": len(test),
        "n_classes": n_classes,
        "original_dim": X.shape[1],
        "reduced_dim": Z_test.shape[1],
        # Fit cost: fit_transform on the development set, so it includes reducing that set.
        "reducer_fit_seconds": fit_s,
        "reducer_inner_fit_seconds": inner_fit_s,
        "classifier_fit_seconds": clf_fit_s,
        "c_search_seconds": sum(r["fit_seconds"] for r in search),
        # Inference cost on the test fold.
        "transform_seconds": transform_s,
        "classifier_predict_seconds": predict_s,
        "downstream_seconds": transform_s + predict_s,
        "transform_ms_per_1k": 1e6 * transform_s / len(test),
        "downstream_ms_per_1k": 1e6 * (transform_s + predict_s) / len(test),
        # Storage, float32, for the whole dataset (development + test).
        "original_embedding_bytes": 4 * len(X) * X.shape[1],
        "reduced_embedding_bytes": 4 * len(X) * Z_test.shape[1],
        "reducer_pickle_bytes": pickled_bytes,
        "reducer_float32_bytes": float32_bytes,
        "classifier_n_iter": n_iter,
        "classifier_converged": converged,
        "search_all_converged": all(r["converged"] for r in search),
        "reducer_warnings": " | ".join(sorted(set(inner_msgs + msgs))),
    }
    return record, search, test, pred
