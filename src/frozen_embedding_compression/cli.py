"""Command line interface. Heavy imports happen after the thread limits are set."""

import argparse
import datetime as dt
import logging
import sys
import time

from . import environment
from .config import load_config, write_json

log = logging.getLogger(__name__)


def build_parser():
    parser = argparse.ArgumentParser(prog="fec", description=__doc__)
    parser.add_argument("--config", help="YAML file (default: configs/benchmark.yaml)")
    parser.add_argument("--results", help="alternative results directory")
    parser.add_argument("--storage", help="base directory for data/, cache/ and results/")
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, help, *axes):
        p = sub.add_parser(name, help=help)
        for axis in axes:
            kind = {"ratios": float, "folds": int}.get(axis, str)
            p.add_argument(f"--{axis}", nargs="+", type=kind, help=f"subset of {axis}")
        return p

    command("prepare", "download, verify, preprocess and split the datasets", "datasets")
    command("tokens", "token statistics of every dataset x encoder", "datasets", "encoders")
    embed = command("embed", "extract the missing embeddings", "datasets", "encoders")
    embed.add_argument("--threads", type=int, help="override threads.encoder")
    run = command(
        "run", "run the missing conditions",
        "datasets", "encoders", "methods", "ratios", "folds",
    )  # fmt: skip
    run.add_argument("--all", action="store_true", help="required to run without any filter")
    for p in (embed, run):
        p.add_argument("--max-hours", type=float, help="stop cleanly before starting more work")
    command("aggregate", "build the result tables")
    command("status", "count completed conditions", "datasets", "encoders")
    return parser


def choose(cfg, args, axis):
    """Validated subset of one experimental axis, in configuration order."""
    if axis == "folds":
        options = list(range(cfg["cv"]["outer_folds"]))
    else:
        options = list(cfg[axis])
    wanted = getattr(args, axis, None)
    if wanted is None:
        return options
    unknown = set(wanted) - set(options)
    if unknown:
        raise SystemExit(f"unknown {axis}: {sorted(unknown)}; options: {options}")
    return [o for o in options if o in wanted]


def setup_logging(cfg, command):
    path = cfg["paths"]["results"] / "logs"
    path.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(path / f"{stamp}-{command}.log"),
        ],
    )
    for noisy in ("httpx", "httpcore", "sentence_transformers", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv=None):
    args = build_parser().parse_args(argv)
    started = time.monotonic()
    cfg = load_config(args.config, args.results, args.storage, getattr(args, "threads", None))
    hours = getattr(args, "max_hours", None)
    cfg["deadline"] = None if hours is None else started + 3600 * hours
    if args.command == "run" and not args.all:
        axes = ("datasets", "encoders", "methods", "ratios", "folds")
        if all(getattr(args, a) is None for a in axes):
            raise SystemExit("refusing to start the full benchmark without --all")

    if args.command == "embed":
        environment.configure(cfg["threads"]["encoder"])
    else:
        environment.configure(
            cfg["threads"]["downstream"], cfg["threads"]["pin_to_performance_cores"]
        )
    setup_logging(cfg, args.command)
    return COMMANDS[args.command](cfg, args)


def save_environment(cfg, command):
    write_json(
        cfg["paths"]["results"] / "environment" / f"{command}.json", environment.describe(cfg)
    )


def cmd_prepare(cfg, args):
    from . import datasets, splits

    for name in choose(cfg, args, "datasets"):
        datasets.prepare(cfg, name)
    datasets.write_tables(cfg)
    prepared = [n for n in cfg["datasets"] if datasets.processed_path(cfg, n).exists()]
    splits.write_summary(cfg, prepared, datasets.load_processed)


def cmd_tokens(cfg, args):
    from . import encoders

    failed = False
    for encoder in choose(cfg, args, "encoders"):
        try:
            encoders.compute_token_stats(cfg, encoder, choose(cfg, args, "datasets"))
        except OSError as error:  # gated or unreachable checkpoint
            log.error("%s: %s", encoder, error)
            failed = True
    encoders.write_token_table(cfg)
    return int(failed)


def cmd_embed(cfg, args):
    from . import encoders

    failed = False
    for encoder in choose(cfg, args, "encoders"):
        try:
            encoders.extract(cfg, encoder, choose(cfg, args, "datasets"))
        except OSError as error:  # gated or unreachable checkpoint
            log.error("%s: %s", encoder, error)
            failed = True
    encoders.write_tables(cfg)
    save_environment(cfg, "embed")
    return int(failed)


def cmd_run(cfg, args):
    from . import aggregate, runner

    save_environment(cfg, "run")
    axes = [choose(cfg, args, a) for a in ("datasets", "encoders", "methods", "ratios", "folds")]
    failures = runner.run(cfg, *axes)
    for failure in failures:
        log.error("failed: %s", " | ".join(map(str, failure)))
    if any((cfg["paths"]["results"] / "raw").glob("*/*/*/fold_*/record.json")):
        aggregate.aggregate(cfg)
    return int(bool(failures))


def cmd_aggregate(cfg, args):
    from . import aggregate

    aggregate.aggregate(cfg)


def cmd_status(cfg, args):
    from . import encoders, runner

    pairs = runner.conditions(cfg, list(cfg["methods"]), cfg["ratios"])
    folds = range(cfg["cv"]["outer_folds"])
    print(f"{'dataset':24}{'encoder':20}{'embeddings':12}conditions")
    for d in choose(cfg, args, "datasets"):
        for e in choose(cfg, args, "encoders"):
            done = sum(
                (runner.condition_dir(cfg, d, e, m, r, f) / "record.json").exists()
                for m, r in pairs
                for f in folds
            )
            cached = encoders.embedding_paths(cfg, e, d)[1].exists()
            print(f"{d:24}{e:20}{'yes' if cached else 'no':12}{done}/{len(pairs) * len(folds)}")


COMMANDS = {
    "prepare": cmd_prepare,
    "tokens": cmd_tokens,
    "embed": cmd_embed,
    "run": cmd_run,
    "aggregate": cmd_aggregate,
    "status": cmd_status,
}

if __name__ == "__main__":
    sys.exit(main())
