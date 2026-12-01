"""Auxiliary dataset inspection, rendering, and generation tools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _cmd_inspect_xiangqi(args: argparse.Namespace) -> int:
    from minibench.datasets.xiangqi.presentation import inspect_record

    try:
        rendered = inspect_record(
            args.task,
            args.id,
            output_format=args.format,
            output=args.output,
        )
    except ValueError as exc:
        raise SystemExit(f"Xiangqi inspection failed: {exc}") from exc
    print(rendered)
    return 0


def _cmd_build_xiangqi_gallery(args: argparse.Namespace) -> int:
    from minibench.datasets.xiangqi.presentation import build_gallery

    output = build_gallery(args.output)
    print(str(output))
    return 0


def _cmd_render_mahjong_visual(args: argparse.Namespace) -> int:
    from minibench.datasets.mahjong.generation import render_mahjong_visual_tasks

    try:
        summary = render_mahjong_visual_tasks(
            tasks_path=args.tasks,
            output=args.output,
            render_dir=args.render_dir,
            overwrite=args.overwrite,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"mahjong visual rendering failed: {exc}") from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_generate_mahjong_static(args: argparse.Namespace) -> int:
    from minibench.datasets.mahjong.generation import generate_mahjong_static_tasks

    try:
        summary = generate_mahjong_static_tasks(
            output=args.output,
            count=args.count,
            seed=args.seed,
            prefix=args.prefix,
            max_attempts=args.max_attempts,
            overwrite=args.overwrite,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"mahjong static task generation failed: {exc}") from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _cmd_generate_mahjong_solo(args: argparse.Namespace) -> int:
    from minibench.datasets.mahjong_solo.generation import generate_mahjong_solo_tasks

    try:
        summary = generate_mahjong_solo_tasks(
            output=args.output,
            count=args.count,
            seed=args.seed,
            prefix=args.prefix,
            max_draws=args.max_draws,
            require_oracle_win=args.require_oracle_win,
            max_initial_shanten=args.max_initial_shanten,
            min_initial_ukeire=args.min_initial_ukeire,
            max_oracle_win_turn=args.max_oracle_win_turn,
            greedy_simulations=args.greedy_simulations,
            min_greedy_win_rate=args.min_greedy_win_rate,
            max_attempts=args.max_attempts,
            overwrite=args.overwrite,
        )
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"mahjong solo task generation failed: {exc}") from exc
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def register_commands(subparsers: argparse._SubParsersAction) -> None:
    tools_parser = subparsers.add_parser(
        "tools",
        help="Offline dataset inspection, rendering, and generation utilities.",
    )
    tool_sub = tools_parser.add_subparsers(dest="tool_command", required=True)

    inspect_xq = tool_sub.add_parser(
        "inspect-xiangqi",
        help="Inspect a Xiangqi v2 record as terminal text, JSON, or PNG.",
    )
    inspect_xq.add_argument("--task", required=True)
    inspect_xq.add_argument("--id", required=True)
    inspect_xq.add_argument(
        "--format",
        choices=("terminal", "json", "png"),
        default="terminal",
    )
    inspect_xq.add_argument("--output", type=Path, default=None)
    inspect_xq.set_defaults(func=_cmd_inspect_xiangqi)

    gallery = tool_sub.add_parser(
        "build-xiangqi-gallery",
        help="Build a self-contained offline HTML gallery for Xiangqi v2 tasks.",
    )
    gallery.add_argument("--output", type=Path, required=True)
    gallery.set_defaults(func=_cmd_build_xiangqi_gallery)

    render_mj = tool_sub.add_parser(
        "render-mahjong-visual",
        help="Render an image mirror of static Mahjong tasks.",
    )
    render_mj.add_argument(
        "--tasks", type=Path, default=Path("data/mahjong/tasks.jsonl")
    )
    render_mj.add_argument(
        "--output", type=Path, default=Path("data/mahjong/visual_tasks.jsonl")
    )
    render_mj.add_argument("--render-dir", type=Path, default=None)
    render_mj.add_argument("--overwrite", action="store_true")
    render_mj.set_defaults(func=_cmd_render_mahjong_visual)

    gen_mj_static = tool_sub.add_parser(
        "generate-mahjong-static",
        help="Generate balanced text-only Mahjong tile-shape tasks.",
    )
    gen_mj_static.add_argument(
        "--output",
        type=Path,
        default=Path("data/mahjong/tasks_generated.jsonl"),
    )
    gen_mj_static.add_argument("--count", type=int, default=90)
    gen_mj_static.add_argument("--seed", type=int, default=20260807)
    gen_mj_static.add_argument("--prefix", default="mj-generated")
    gen_mj_static.add_argument("--max-attempts", type=int, default=None)
    gen_mj_static.add_argument("--overwrite", action="store_true")
    gen_mj_static.set_defaults(func=_cmd_generate_mahjong_static)

    gen_mj_solo = tool_sub.add_parser(
        "generate-mahjong-solo",
        help="Generate single-player Riichi Mahjong draw-discard tasks.",
    )
    gen_mj_solo.add_argument(
        "--output",
        type=Path,
        default=Path("data/mahjong_solo/tasks_win.jsonl"),
    )
    gen_mj_solo.add_argument("--count", type=int, default=50)
    gen_mj_solo.add_argument("--seed", type=int, default=20260702)
    gen_mj_solo.add_argument("--prefix", default="mj-solo")
    gen_mj_solo.add_argument("--max-draws", type=int, default=18)
    gen_mj_solo.add_argument("--require-oracle-win", action="store_true")
    gen_mj_solo.add_argument("--max-initial-shanten", type=int, default=None)
    gen_mj_solo.add_argument("--min-initial-ukeire", type=int, default=0)
    gen_mj_solo.add_argument("--max-oracle-win-turn", type=int, default=None)
    gen_mj_solo.add_argument("--greedy-simulations", type=int, default=0)
    gen_mj_solo.add_argument("--min-greedy-win-rate", type=float, default=0.0)
    gen_mj_solo.add_argument("--max-attempts", type=int, default=None)
    gen_mj_solo.add_argument("--overwrite", action="store_true")
    gen_mj_solo.set_defaults(func=_cmd_generate_mahjong_solo)
