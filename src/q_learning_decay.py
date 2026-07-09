"""Backward-compatible entry point for the original decay experiment.

The production version of the project lives in the ``persuasive_ads`` package.
This file is kept so the original course script path still runs Case i.
"""

from persuasive_ads.cli import main


if __name__ == "__main__":
    import sys

    raise SystemExit(main(["--case", "case_i", *sys.argv[1:]]))
