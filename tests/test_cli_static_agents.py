from contextlib import redirect_stderr
import io
import unittest

from minibench.cli import build_parser


class UnifiedAgentCliTests(unittest.TestCase):
    def test_unified_run_command_accepts_reasoning_agents_across_all_games(self):
        parser = build_parser()

        cases = [
            ["run", "--task", "xiangqi_direct", "--agent", "cot"],
            ["run", "--task", "one_stroke_direct", "--agent", "tot"],
            ["run", "--task", "zebra_direct", "--agent", "cot"],
            ["run", "--task", "mahjong_direct", "--agent", "critic-refine"],
        ]
        for argv in cases:
            with self.subTest(task=argv[2], agent=argv[-1]):
                args = parser.parse_args(argv)
                self.assertEqual(args.agent, argv[-1])

    def test_legacy_fragmented_commands_are_removed(self):
        for argv in (
            ["evaluate-one-stroke", "--rule-mode", "all"],
            ["evaluate-zebra"],
            ["evaluate-mahjong"],
            ["run-task", "xiangqi-mate-in-one"],
        ):
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    build_parser().parse_args(argv)
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
