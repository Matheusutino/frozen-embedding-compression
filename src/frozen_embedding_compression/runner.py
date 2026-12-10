"""Incremental execution. Each condition owns one directory; record.json marks completion."""

import datetime as dt
import json
import logging
import os
import resource
import time

import pandas as pd
from threadpoolctl import threadpool_limits

from .config import digest, out_of_time, write_json, write_parquet
from .datasets import load_processed
from .encoders import load_embeddings
from .environment import cpu_model
from .evaluation import evaluate
from .reducers import warm_up
from .splits import load_or_create

log = logging.getLogger(__name__)


def conditions(cfg, methods, ratios):
    """(method, ratio) pairs; the uncompressed baseline exists only at 100%."""
    pairs = [("original", 1.0)] if "original" in methods else []
    return pairs + [(m, r) for m in methods if m != "original" for r in ratios]


def condition_dir(cfg, dataset, encoder, method, ratio, fold):
    name = f"{method}_{round(100 * ratio):03d}"
    return cfg["paths"]["results"] / "raw" / dataset / encoder / name / f"fold_{fold}"


def condition_fingerprint(cfg, method, ratio, fold, splits_id, embeddings_id):
    """Everything that determines a result. A change makes the stored one stale."""
    return digest(
        {
            "seed": cfg["seed"],
            "method": method,
            "params": cfg["methods"][method]["params"],
            "ratio": ratio,
            "fold": fold,
            "classifier": cfg["classifier"],
            "threads": cfg["threads"]["downstream"],
            "splits": splits_id,
            "embeddings": embeddings_id,
        }
    )


def config_id(cfg, method):
    """Configuration behind a record, independent of data: guards against mixed aggregation."""
    params = cfg["methods"][method]["params"]
    return digest([cfg["seed"], cfg["cv"], cfg["classifier"], cfg["threads"]["downstream"], params])


def is_done(path, fingerprint):
    record = path / "record.json"
    if not record.exists():
        return False
    if json.loads(record.read_text())["record"]["fingerprint"] == fingerprint:
        return True
    log.warning("stale result, recomputing: %s", path)
    return False


def run(cfg, datasets, encoders, methods, ratios, folds):
    """Run every missing condition. Returns the list of failures."""
    pairs = conditions(cfg, methods, ratios)
    total = len(datasets) * len(encoders) * len(pairs) * len(folds)
    done = computed = reused = 0
    failures, warmed, start = [], False, time.perf_counter()

    for dataset in datasets:
        df = load_processed(cfg, dataset)
        y = df["label"].to_numpy()
        roles, splits_id = load_or_create(cfg, dataset, df)
        for encoder in encoders:
            try:
                X, meta = load_embeddings(cfg, encoder, dataset)
            except FileNotFoundError as error:
                log.error("%s", error)
                failures.append((dataset, encoder, str(error)))
                done += len(pairs) * len(folds)
                continue
            for fold in folds:
                for method, ratio in pairs:
                    done += 1
                    path = condition_dir(cfg, dataset, encoder, method, ratio, fold)
                    fp = condition_fingerprint(cfg, method, ratio, fold, splits_id, meta["sha256"])
                    if is_done(path, fp):
                        reused += 1
                        continue
                    if out_of_time(cfg):
                        log.warning("time budget spent; run again to continue")
                        log.info("computed %d, reused %d", computed, reused)
                        return failures
                    if not warmed:
                        warm_up(cfg)
                        warmed = True
                    tag = f"{dataset}/{encoder}/{method}@{ratio:.2f}/fold{fold}"
                    t0 = time.perf_counter()
                    try:
                        with threadpool_limits(cfg["threads"]["downstream"]):
                            record, search, test, pred = evaluate(
                                X, y, roles[:, fold], method, ratio, cfg
                            )
                    except Exception as error:  # keep going; the condition stays pending
                        log.exception("FAILED %s", tag)
                        failures.append((tag, type(error).__name__, str(error)))
                        continue
                    keys = {
                        "dataset": dataset,
                        "encoder": encoder,
                        "method": method,
                        "family": cfg["methods"][method]["family"],
                        "ratio": ratio,
                        "fold": fold,
                    }
                    predictions = pd.DataFrame(
                        {
                            "example_id": df["example_id"].to_numpy()[test],
                            "y_true": y[test],
                            "y_pred": pred,
                        }
                    )
                    write_parquet(path / "predictions.parquet", predictions)
                    record = {
                        **keys,
                        **record,
                        "condition_seconds": time.perf_counter() - t0,
                        "load_average_1m": os.getloadavg()[0],
                        "cpu": cpu_model(),  # resumed runs may span different machines
                        # High-water mark of the process so far, not of this condition alone.
                        "process_peak_rss_bytes": 1024
                        * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "finished_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                        "fingerprint": fp,
                        "config_id": config_id(cfg, method),
                    }
                    write_json(
                        path / "record.json",
                        {"record": record, "c_search": [{**keys, **r} for r in search]},
                    )
                    computed += 1
                    log.info(
                        "[%d/%d] %s F1=%.4f C=%g fit=%.1fs total=%.1fs",
                        done,
                        total,
                        tag,
                        record["macro_f1"],
                        record["selected_C"],
                        record["reducer_fit_seconds"],
                        record["condition_seconds"],
                    )
    log.info(
        "computed %d, reused %d, failed %d, in %.0fs",
        computed,
        reused,
        len(failures),
        time.perf_counter() - start,
    )
    return failures
