"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from liveqa_evals import config as cfgmod
from liveqa_evals import dataset, results, runner


def _cmd_validate_config(args: argparse.Namespace) -> int:
    try:
        cfg = cfgmod.load(args.config)
    except cfgmod.ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2

    problems = cfgmod.check(cfg)
    if problems:
        print("config is not valid:\n", file=sys.stderr)
        for line in problems:
            print(f"  - {line}", file=sys.stderr)
        return 1

    models = cfg.suite(args.suite) if args.suite else ([cfg.llm(args.model)] if args.model else [])

    print(f"config OK: {args.config}")
    print(f"  models defined   {len(cfg.data.get('llm', {}))}")
    print(f"  suites           {', '.join(sorted(cfg.data.get('suites', {}))) or '-'}")
    print(f"  grader           {cfg.grader().name} -> {cfg.grader().id}")
    print(f"  lanes            {', '.join(sorted(cfg.dataset.get('lanes', {})))}")
    print(f"  search backend   {cfg.search.get('backend')}")
    print(f"  snapshot         {cfg.dataset.get('snapshot')}")
    rates = len(cfg.prices.models)
    print(f"  prices           {rates} model(s) priced, as_of {cfg.prices.as_of or '-'}")

    if not models:
        print("\nPass --model or --suite to also check credentials for a specific run.")
        return 0

    sys.stdout.flush()  # keep the summary above the error when both are a terminal

    # A run needs the grader and the search key; a model without its own key is
    # skipped rather than fatal, so report the two cases differently.
    essential = cfg.essential_keys(needs_search=True)
    if essential:
        print("\nmissing required credentials:", file=sys.stderr)
        for provider, var in essential:
            print(f"  - {var}   (provider: {provider})", file=sys.stderr)
        print(
            "\nThe grader scores every answer whichever model you test, and the\n"
            "search arm needs the search key. Set them in .env - see .env.example.",
            file=sys.stderr,
        )
        return 1

    runnable, skipped = cfg.partition_models(models)
    if runnable:
        print(f"\nready to run: {', '.join(m.name for m in runnable)}")
    for model, var in skipped:
        print(f"would skip {model.name}: {var} is not set")
    if not runnable:
        print("\nNo selected model has a key set, so nothing would run.", file=sys.stderr)
        return 1
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cfg = cfgmod.load(args.config)
    print("models:")
    for name in sorted(cfg.data.get("llm", {})):
        spec = cfg.llm(name)
        effort = f"  effort={spec.reasoning_effort}" if spec.reasoning_effort else ""
        print(f"  {name:28} {spec.id}{effort}")
    print("\nsuites:")
    for name, members in sorted(cfg.data.get("suites", {}).items()):
        print(f"  {name:28} {len(members)} models")
    return 0


def _resolve_credentials(
    cfg: cfgmod.Config,
    models: list[cfgmod.LLMSpec],
    arms: list[str],
    *,
    explicit_model: bool,
) -> tuple[list[cfgmod.LLMSpec] | None, dict[str, str]]:
    """Work out what can actually run, before anything is spent.

    Returns ``(runnable, skipped)``, or ``(None, {})`` when the run should stop.
    A missing per-model key costs that model; a missing grader or search key
    stops everything, because neither can be worked around.
    """
    essential = cfg.essential_keys(needs_search="search" in arms)
    if essential:
        for provider, var in essential:
            print(f"missing required credential: {var} (provider: {provider})", file=sys.stderr)
        print(
            "\nThe grader scores every answer whichever model you test, and the\n"
            "search arm needs the search key. Set them in .env - see .env.example.",
            file=sys.stderr,
        )
        return None, {}

    runnable, skipped = cfg.partition_models(models)

    # An explicit --model is the entire request. Skipping it would do nothing
    # and still report success, so this one is an error.
    if explicit_model and skipped:
        model, var = skipped[0]
        print(f"missing credential for {model.name}: {var} is not set.", file=sys.stderr)
        print("Set it in .env - see .env.example.", file=sys.stderr)
        return None, {}

    for model, var in skipped:
        print(f"skipping {model.name}: {var} is not set", file=sys.stderr)

    if not runnable:
        print(
            "\nNothing to run: every selected model is missing its API key.",
            file=sys.stderr,
        )
        return None, {}

    return runnable, {model.name: var for model, var in skipped}


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = cfgmod.load(args.config)

    selected = [cfg.llm(args.model)] if args.model else cfg.suite(args.suite)
    arms = [args.arm] if args.arm else list(cfg.run.get("arms", ["search", "no_search"]))

    models, skipped = _resolve_credentials(cfg, selected, arms, explicit_model=bool(args.model))
    if models is None:
        return 1

    snapshot_wanted = args.snapshot or cfg.dataset.get("snapshot", "latest")
    limit = args.limit if args.limit is not None else cfg.run.get("limit")

    snapshot = dataset.load_lane(cfg, args.lane, snapshot_wanted, limit)

    concurrency = args.concurrency or int(cfg.run.get("concurrency", 10))
    repeats = args.repeats or int(cfg.run.get("repeats", 1))
    rows, errors = runner.run_rows(
        cfg, models, arms, snapshot.rows, concurrency=concurrency, repeats=repeats
    )
    for message in errors:
        print(f"  row failed: {message}", file=sys.stderr)

    prov = runner.provenance(cfg, args.lane, snapshot.date, snapshot.config_name, skipped)
    output = results.RunOutput(provenance=prov, rows=rows)
    _write_results(cfg, output)

    # Refuse to present a table when too many rows failed: a heavily-errored run
    # is not trustworthy, and reporting it as if it were invites a misuse.
    rate = len(errors) / len(rows) if rows else 0.0
    threshold = float(cfg.run.get("max_error_rate", 0.10))
    if rate > threshold:
        print(
            f"refusing to report: {len(errors)}/{len(rows)} rows failed ({rate:.1%}), "
            f"above max_error_rate {threshold:.0%}",
            file=sys.stderr,
        )
        return 1

    # Say what is missing from the table before showing it, so a short table is
    # never mistaken for a complete one.
    if skipped:
        print(f"\nnot run ({len(skipped)} skipped, no API key): {', '.join(sorted(skipped))}")
    print(results.render_summary(output.rows))
    return 0


def _write_results(cfg: cfgmod.Config, output: results.RunOutput) -> None:
    out_dir = Path(cfg.paths.get("results_dir", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = output.provenance.timestamp.replace("+00:00", "Z").replace(":", "")
    path = out_dir / f"run-{stamp}.json"
    results.write_json(output, str(path))
    print(f"\nwrote {path}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="liveqa-evals",
        description="Run the LiveQA benchmark against any model, with or without search.",
    )
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate-config",
        help="check the config resolves, and that credentials for a run are present",
    )
    group = validate.add_mutually_exclusive_group()
    group.add_argument("--model", help="check credentials for one model")
    group.add_argument("--suite", help="check credentials for a suite")
    validate.set_defaults(func=_cmd_validate_config)

    listing = sub.add_parser("list", help="list the models and suites defined in the config")
    listing.set_defaults(func=_cmd_list)

    run = sub.add_parser("run", help="run the benchmark and grade the answers")
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="one model name from config llm:")
    target.add_argument("--suite", help="one suite name; runs every model in it")
    run.add_argument("--lane", required=True, help="standard or deep")
    run.add_argument("--arm", choices=["search", "no_search"], help="run one arm only")
    run.add_argument("--limit", type=int, help="run only the first N rows of the lane")
    run.add_argument(
        "--snapshot",
        help="snapshot date YYYY-MM-DD, or 'latest' (default: config dataset.snapshot)",
    )
    run.add_argument(
        "--concurrency",
        type=int,
        help="max parallel row tasks (default: config run.concurrency)",
    )
    run.add_argument(
        "--repeats",
        type=int,
        help="run each row N times; report a mean + standard error (default: run.repeats)",
    )
    run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except cfgmod.ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
