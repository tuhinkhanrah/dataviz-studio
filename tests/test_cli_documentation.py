import argparse
import re
import subprocess
import sys
from pathlib import Path

import pytest

from cli import generate as main
from cli import storyboard, youtube


@pytest.mark.parametrize("command", [
    "generate", "youtube", "storyboard", "cleanup", "notifier", "schedule", "runner",
])
def test_module_entry_points_show_help(command):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", f"cli.{command}", "--help"],
        cwd=root, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()


def test_readme_lists_main_storyboard_and_youtube_options():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

    def options(parser):
        for action in parser._actions:
            yield from action.option_strings
            if isinstance(action, argparse._SubParsersAction):
                for subparser in action.choices.values():
                    yield from options(subparser)

    for parser in (main.build_parser(), storyboard.build_parser(), youtube.build_parser()):
        missing = [
            option for option in options(parser)
            if not re.search(r"(?<![\w-])" + re.escape(option) + r"(?![\w-])", readme)
        ]
        assert not missing, f"Undocumented command-line options: {missing}"
