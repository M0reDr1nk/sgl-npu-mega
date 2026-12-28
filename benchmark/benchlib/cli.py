"""``bench`` command line.

Examples::

    bench config show -c configs/runs/glm53_report_perf.yml
    bench plan -c configs/runs/glm53_report_perf.yml
    bench run -c configs/runs/glm53_report_perf.yml
    bench run -c configs/runs/glm53_report_perf.yml
    bench serve start sglang_spec
    bench serve stop results/<model>/serve/sglang_spec
    bench wait --check
    bench report results/<model>/<run-dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .compare import pair_quality
from .config import Config, ConfigError, load_config
from .executor import execute
from .ops import serve_start, serve_status, serve_stop, wait_cards
from .plan import build_plan
from .report import generate_report


def _config(args: argparse.Namespace) -> Config:
    path = Path(args.config)
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    return load_config(path)


def _suites(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    suites: set[str] = set()
    for value in values:
        for item in value.split(","):
            if item.strip():
                suites.add(item.strip())
    return suites


def cmd_config_show(args: argparse.Namespace) -> int:
    cfg = _config(args)
    print(yaml.safe_dump(cfg.as_dict(), sort_keys=False))
    print("sources:")
    for key in sorted(cfg.sources):
        print(f"  {key}: {cfg.sources[key]}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    cfg = _config(args)
    plan = build_plan(cfg, str(args.config))
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(f"run_id: {plan.run_id}")
        for group in plan.groups:
            print(f"server {group.server.key}")
            for point in group.perf_points:
                print(
                    f"  {point.suite:8s} {point.id}  "
                    f"isl={point.workload.isl} osl={point.workload.osl} "
                    f"requests={point.workload.requests} loadgen={point.loadgen}"
                )
            for point in group.quality_points:
                print(f"  {point.suite:8s} {point.id}  loadgen={point.loadgen}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _config(args)
    if args.loadgen:
        cfg.set("run.perf_loadgen", args.loadgen, "cli")
    if args.evaluator:
        cfg.set("quality.evaluator", args.evaluator, "cli")
    if args.quality_limit is not None:
        cfg.set("quality.limit", args.quality_limit, "cli")
    plan = build_plan(cfg, str(args.config))
    selected_suites = _suites(args.suite)
    if selected_suites is None:
        selected_suites = set(cfg.get("run.suites") or [])
    run_dir = execute(
        plan,
        cfg,
        suites=selected_suites,
        resume=args.resume,
        dry_run=args.dry_run,
        no_stop=args.no_stop,
        loadgen_override=args.loadgen,
        evaluator_override=args.evaluator,
        only=args.only,
        run_id=args.run_id,
        results_root=args.results_root,
        quality_limit=args.quality_limit,
    )
    print(run_dir)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    cfg = _config(args)
    if args.action == "start":
        if not args.mode:
            raise ConfigError("serve start needs a mode")
        run_dir = Path(args.run_dir) if args.run_dir else None
        print(serve_start(cfg, args.mode, run_dir))
        return 0
    if args.action == "stop":
        if not args.run_dir:
            raise ConfigError("serve stop needs --run-dir")
        serve_stop(cfg, Path(args.run_dir))
        return 0
    if args.action == "status":
        run_dir = Path(args.run_dir) if args.run_dir else None
        print(json.dumps(serve_status(cfg, run_dir), indent=2))
        return 0
    if args.action == "modes":
        from .stacks import SGLangStack

        stack = SGLangStack(cfg)
        for mode in stack.modes():
            try:
                print(f"{mode:24s} {stack.resolve_mode(mode)}")
            except ConfigError as exc:
                print(f"{mode:24s} unresolved: {exc}")
        return 0
    raise ConfigError(f"unknown serve action {args.action}")


def cmd_wait(args: argparse.Namespace) -> int:
    cfg = _config(args)
    return 0 if wait_cards(cfg, check_only=args.check) else 1


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    path = generate_report(run_dir)
    print(path)
    return 0


def cmd_table(args: argparse.Namespace) -> int:
    from .tables import render_tables

    if args.baseline:
        baseline = Path(args.baseline)
        candidate = Path(args.run_dir)
    else:
        baseline = Path(args.run_dir)
        candidate = None
    print(
        render_tables(
            baseline,
            candidate,
            title=args.title,
            include_perf=not args.itl_only,
            include_itl=not args.perf_only,
        )
    )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    if args.kind != "quality":
        raise ConfigError("only 'bench compare quality' is implemented")
    with Path(args.baseline).open("r", encoding="utf-8") as fh:
        base = json.load(fh)
    with Path(args.candidate).open("r", encoding="utf-8") as fh:
        cand = json.load(fh)
    if base.get("status") != "ok" or cand.get("status") != "ok":
        raise ConfigError(
            "quality compare requires status=ok on both sides; "
            f"baseline={base.get('status')!r} candidate={cand.get('status')!r}"
        )
    print(json.dumps(pair_quality(base, cand), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    config_cmd = sub.add_parser("config", help="inspect merged configuration")
    config_sub = config_cmd.add_subparsers(dest="action", required=True)
    config_show = config_sub.add_parser("show")
    config_show.add_argument("-c", "--config", required=True)
    config_show.set_defaults(func=cmd_config_show)

    plan_cmd = sub.add_parser("plan", help="expand a run into server groups and points")
    plan_cmd.add_argument("-c", "--config", required=True)
    plan_cmd.add_argument("--json", action="store_true")
    plan_cmd.set_defaults(func=cmd_plan)

    run_cmd = sub.add_parser("run", help="execute a run")
    run_cmd.add_argument("-c", "--config", required=True)
    run_cmd.add_argument("--suite", action="append", help="perf/quality/capacity (repeatable or comma list)")
    run_cmd.add_argument("--loadgen", help="override perf loadgen")
    run_cmd.add_argument("--evaluator", help="override quality evaluator")
    run_cmd.add_argument("--resume", action="store_true")
    run_cmd.add_argument("--dry-run", action="store_true")
    run_cmd.add_argument("--no-stop", action="store_true")
    run_cmd.add_argument("--only", help="only points whose id contains this substring")
    run_cmd.add_argument("--run-id")
    run_cmd.add_argument("--results-root")
    run_cmd.add_argument("--quality-limit", type=int)
    run_cmd.set_defaults(func=cmd_run)

    serve_cmd = sub.add_parser("serve", help="server lifecycle")
    serve_cmd.add_argument("action", choices=["start", "stop", "status", "modes"])
    serve_cmd.add_argument("mode", nargs="?")
    serve_cmd.add_argument("-c", "--config", required=True)
    serve_cmd.add_argument("--run-dir")
    serve_cmd.set_defaults(func=cmd_serve)

    wait_cmd = sub.add_parser("wait", help="wait until the NPU cards look idle")
    wait_cmd.add_argument("-c", "--config", required=True)
    wait_cmd.add_argument("--check", action="store_true")
    wait_cmd.set_defaults(func=cmd_wait)

    report_cmd = sub.add_parser("report", help="regenerate report for a run dir")
    report_cmd.add_argument("run_dir")
    report_cmd.set_defaults(func=cmd_report)

    table_cmd = sub.add_parser(
        "table", help="markdown latency/ITL tables for one run or a baseline/candidate pair"
    )
    table_cmd.add_argument("run_dir")
    table_cmd.add_argument("--baseline", help="left-hand run for a side-by-side table")
    table_cmd.add_argument("--title")
    table_cmd.add_argument("--perf-only", action="store_true")
    table_cmd.add_argument("--itl-only", action="store_true")
    table_cmd.set_defaults(func=cmd_table)

    compare_cmd = sub.add_parser("compare", help="paired result comparison")
    compare_cmd.add_argument("kind", choices=["quality"])
    compare_cmd.add_argument("--baseline", required=True)
    compare_cmd.add_argument("--candidate", required=True)
    compare_cmd.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"bench: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("bench: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
