"""Command-line interface: ``breakingpoint analyze file.yaml``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from breakingpoint.correlation import build_model, build_scenario
from breakingpoint.exact import ORDERINGS, Conditioned, compile_model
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


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def cmd_analyze(args: argparse.Namespace) -> int:
    graph = _load(args.file, args.case)
    scenario = build_scenario(graph)
    cm = compile_model(graph, build_model(graph, scenario, "independent"), ordering=args.ordering)
    p = Conditioned(cm).p_holds()
    print(graph.source.title)
    print(f"  P(conclusion holds) = {p:.6f}  ({_pct(p)})")
    print(f"  P(conclusion fails) = {1 - p:.6f}")
    print(f"  BDD nodes: {cm.conclusion_size} (ordering: {args.ordering})")
    for w in graph.warnings:
        print(f"  warning: {w}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    report = check(parse_text(Path(args.file).read_text(encoding="utf-8")))
    for issue in report.errors:
        print(f"error: {issue}")
    for issue in report.warnings:
        print(f"warning: {issue}")
    if report.ok:
        print("ok: the argument map is valid")
    return 0 if report.ok else 2


def cmd_schema(args: argparse.Namespace) -> int:
    sys.stdout.write(json_schema_text())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="breakingpoint",
        description="Fault-tree analysis for scientific arguments.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("analyze", help="analyse an argument map")
    a.add_argument("file", help="argument map (YAML or JSON)")
    a.add_argument("--case", help="case name, when FILE is a textbook-cases file")
    a.add_argument(
        "--ordering", default="dfs", choices=sorted(ORDERINGS), help="BDD variable order"
    )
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
    except ArgumentMapError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
