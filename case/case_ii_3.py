"""Run Case ii.3: supplier and retailer both advertise in a Stackelberg game."""

from persuasive_ads.cli import main


if __name__ == "__main__":
    import sys

    raise SystemExit(main(["--case", "case_ii_3", *sys.argv[1:]]))
