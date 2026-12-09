"""Evaluate registry checkpoints on validation, or on the official test split once selection is locked.

Run from the repository root with python -m scripts.evaluate_models.
"""
import argparse

from src.evaluate import DEFAULT_BATCH, SPLITS, evaluate_registry
from src.member2_data import DEFAULT_MANIFEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--output", default="reports/evaluation")
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--confirm-locked", action="store_true",
                        help="Required for --split test: model selection is locked (gate K3).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    args = parser.parse_args()
    frame = evaluate_registry(args.registry, args.output, args.split, args.confirm_locked,
                              args.manifest, args.batch_size)
    print(frame[["experiment_id", "model", "accuracy", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
