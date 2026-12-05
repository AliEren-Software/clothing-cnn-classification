"""Run from the repository root with python -m scripts.train_member2."""
import argparse

from src.member2_data import DEFAULT_MANIFEST
from src.training import EXPERIMENTS, run_experiment
from src.utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--output", default=ROOT)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--parent-metadata")
    parser.add_argument("--persist")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    print(run_experiment(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
