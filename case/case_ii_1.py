"""Run Case ii.1: supplier chooses wholesale price; retailer chooses price and ads."""

from persuasive_ads.cli import main


if __name__ == "__main__":
    import sys

    raise SystemExit(main(["--case", "case_ii_1", *sys.argv[1:]]))
