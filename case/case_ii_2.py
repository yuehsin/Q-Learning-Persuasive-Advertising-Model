"""Run Case ii.2: supplier chooses advertising and wholesale price; retailer prices."""

from persuasive_ads.cli import main


if __name__ == "__main__":
    import sys

    raise SystemExit(main(["--case", "case_ii_2", *sys.argv[1:]]))
