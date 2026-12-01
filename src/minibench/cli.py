"""MiniBench CLI: unified benchmark runner, offline scorer, and utilities."""
from __future__ import annotations

import argparse

from minibench.commands import run, scoring, tools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="minibench",
        description="MiniBench: Unified Multi-Dimensional Benchmark for LLM Agent Architectures.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run.register_commands(subparsers)
    scoring.register_commands(subparsers)
    tools.register_commands(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
