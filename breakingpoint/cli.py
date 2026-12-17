"""Command-line interface.

Examples::

    breakingpoint analyze examples/demo-zentrolin.yaml
    breakingpoint analyze examples/demo-zentrolin.yaml --fail S3 --shock dataset:panel-x=0.2
    breakingpoint analyze examples/textbook-cases.yaml --case bridge --json
    breakingpoint validate my-map.yaml
    breakingpoint schema > schema/argument.schema.json
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from breakingpoint.correlation import ScenarioError
from breakingpoint.exact import ORDERINGS
from breakingpoint.examples import load_textbook_cases
from breakingpoint.model import (
    ArgumentGraph,
    ArgumentMapError,
    Issue,
    check,
    compile_graph,
    json_schema_text,
    load_map,
    parse_text,
)
from breakingpoint.report import AnalysisError, AnalysisOptions, AnalysisResult, RankedSet, analyze


def _load(path: str, case: str | None) -> ArgumentGraph:
    if case is not None:
        cases = load_textbook_cases(Path(path))
        if case not in cases:
            known = ", ".join(sorted(cases))
            raise ArgumentMapError(
                [Issue("error", "unknown_case", f"no case {case!r}; choose from {known}")]
            )
        return compile_graph(cases[case].argument)
    return compile_graph(load_map(path))


def _pairs(values: list[str] | None, flag: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in values or []:
        key, sep, val = item.rpartition("=")
        if not sep or not key:
            raise SystemExit(f"error: {flag} expects ID=VALUE, got {item!r}")
        try:
            out[key] = float(val)
        except ValueError:
            raise SystemExit(f"error: {flag} value for {key} is not a number: {val!r}") from None
    return out


def _pct(x: float | None) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def _num(x: float | None) -> str:
    return "   n/a" if x is None else f"{x:6.3f}"


def _set_line(c: RankedSet) -> str:
    names = " + ".join(m.id if m.kind == "study" else f"[shock {m.id}]" for m in c.members)
    return f"{names:<40} P(all fail) = {c.probability:.4f}"


def print_report(r: AnalysisResult, top: int) -> None:
    """Human-readable report on stdout."""
    print(r.title)
    if r.method_used == "exact" and r.bdd_nodes is not None:
        sizes = ", ".join(f"{k} {v}" for k, v in r.bdd_nodes.items())
        print(f"Method: exact (BDD nodes: {sizes})")
    else:
        print("Method: Monte Carlo")
    if r.failed_studies:
        print(f"Observed failures: {', '.join(r.failed_studies)}")
    print()
    print(f"  {'':22}{'independent':>12}{'correlated':>12}")
    holds = f"{_pct(r.p_holds_independent):>12}{_pct(r.p_holds_correlated):>12}"
    fails = f"{_pct(r.p_fails_independent):>12}{_pct(r.p_fails_correlated):>12}"
    print(f"  {'P(conclusion holds)':22}{holds}")
    print(f"  {'P(conclusion fails)':22}{fails}")
    if r.mc_interval:
        for name, iv in r.mc_interval.items():
            print(
                f"  95% Wilson interval ({name}): [{iv.low:.4f}, {iv.high:.4f}] from "
                f"{iv.accepted_samples:,}/{iv.samples:,} samples, seed {iv.seed}"
            )
    print(f"  {r.gap_sentence}")
    print()
    bp = "n/a" if r.breaking_point_number is None else str(r.breaking_point_number)
    print(f"Breaking point: {bp}")
    print(f"  {r.breaking_point_sentence}")
    print(f"  Smallest cut sets ({r.total_cut_sets} in total):")
    for i, c in enumerate(r.min_cut_sets[:top], 1):
        print(f"    {i}. {_set_line(c)}")
    if any(s.active for s in r.shocks):
        print(f"  With shared flaws ({r.total_cut_sets_correlated} in total):")
        for i, c in enumerate(r.min_cut_sets_correlated[:top], 1):
            print(f"    {i}. {_set_line(c)}")
    print()
    print("Replicate next:")
    if not r.replicate_next:
        print("  (no study would change the conclusion's probability)")
    for i, rep in enumerate(r.replicate_next, 1):
        print(f"  {i}. {rep.study} ({rep.text}): replication value {rep.replication_value:.3f}")
        print(f"     {rep.reason}")
    print()
    print(f"Importance ({r.importance_model} model):")
    header = ["p", "Birnb.", "Crit.", "F-V", "RAW", "RRW", "Repl."]
    print(f"  {'study':<8}" + "".join(f"{h:>8}" for h in header) + f"{'rank':>6}")
    for row in r.importance:
        rank = "-" if row.rank is None else str(row.rank)
        values = [
            row.p,
            row.birnbaum,
            row.criticality,
            row.fussell_vesely,
            row.raw,
            row.rrw,
            row.replication_value,
        ]
        print(f"  {row.study:<8}" + "".join(f"{_num(v):>8}" for v in values) + f"{rank:>6}")
    if r.truncated:
        print("\nNote: some lists were truncated; see 'truncation' in --json output.")
    for w in r.warnings:
        print(f"warning: {w}")


def cmd_analyze(args: argparse.Namespace) -> int:
    """``analyze``: run the full analysis and print a report (or JSON). Returns an exit code."""
    graph = _load(args.file, args.case)
    options = AnalysisOptions(
        mode=args.mode,
        samples=args.samples,
        seed=args.seed,
        correlation_scale=args.correlation_scale,
        failed_studies=[s for item in args.fail or [] for s in item.split(",") if s],
        overrides=_pairs(args.set, "--set"),
        shock_overrides=_pairs(args.shock, "--shock"),
        cut_set_cap=args.cap,
        ordering=args.ordering,
    )
    result = analyze(graph, options)
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print_report(result, args.top)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """``validate``: print every error and warning; exit code 0 when the map is valid."""
    report = check(parse_text(Path(args.file).read_text(encoding="utf-8")))
    for issue in report.errors:
        print(f"error: {issue}")
    for issue in report.warnings:
        print(f"warning: {issue}")
    if report.ok:
        print("ok: the argument map is valid")
    return 0 if report.ok else 2


def cmd_schema(args: argparse.Namespace) -> int:
    """``schema``: print the JSON Schema generated from the Pydantic models."""
    sys.stdout.write(json_schema_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for documentation and tests)."""
    parser = argparse.ArgumentParser(
        prog="breakingpoint",
        description="Fault-tree analysis for scientific arguments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="analyse an argument map")
    a.add_argument("file", help="argument map (YAML or JSON)")
    a.add_argument("--case", help="case name, when FILE is a textbook-cases file")
    a.add_argument("--mode", default="auto", choices=["exact", "montecarlo", "auto"])
    a.add_argument("--samples", type=int, default=100_000, help="Monte Carlo samples")
    a.add_argument("--seed", type=int, default=20_240_601, help="Monte Carlo seed")
    a.add_argument(
        "--correlation-scale", type=float, default=1.0, help="multiply every group shock"
    )
    a.add_argument(
        "--fail", action="append", metavar="IDS", help="studies observed to fail (comma-separated)"
    )
    a.add_argument("--set", action="append", metavar="ID=P", help="override a study's trust")
    a.add_argument("--shock", action="append", metavar="GROUP=S", help="override a group's shock")
    a.add_argument(
        "--ordering", default="dfs", choices=sorted(ORDERINGS), help="BDD variable order"
    )
    a.add_argument("--cap", type=int, default=500, help="maximum cut sets listed")
    a.add_argument("--top", type=int, default=5, help="cut sets to print")
    a.add_argument("--json", action="store_true", help="print the full result as JSON")
    a.set_defaults(func=cmd_analyze)
    v = sub.add_parser("validate", help="check an argument map without analysing it")
    v.add_argument("file")
    v.set_defaults(func=cmd_validate)
    sc = sub.add_parser("schema", help="print the JSON Schema for argument maps")
    sc.set_defaults(func=cmd_schema)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Returns a process exit code (0 ok, 2 invalid input)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (ArgumentMapError, ScenarioError, AnalysisError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"error: invalid option: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
