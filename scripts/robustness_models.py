"""Gaussian-noise and translation robustness of registry checkpoints.

Run from the repository root with python -m scripts.robustness_models.
"""
import argparse

from src.evaluate import DEFAULT_BATCH, SPLITS
from src.member2_data import DEFAULT_MANIFEST
from src.robustness import robustness_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", default="reports/robustness")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--confirm-locked", action="store_true",
                        help="Required for --split test: model selection is locked (gate K3).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--limit", type=int, help="Development only: evaluate the first N images.")
    args = parser.parse_args()
    _, summary = robustness_registry(args.registry, args.output, args.split, args.confirm_locked,
                                     args.manifest, args.batch_size, args.limit)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
