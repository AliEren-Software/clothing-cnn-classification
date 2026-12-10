"""Exercise the separable CNN and EfficientNetB0 stages offline in an isolated development directory."""
import argparse
from pathlib import Path

from src.training import run_experiment
from src.utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    parent = None
    for experiment in ("E02", "E05", "E06", "A03", "A04"):
        result = run_experiment(experiment, output=args.output, development=True,
                                parent_metadata=parent if experiment == "E06" else None,
                                batch_size=4)
        print(result, flush=True)
        if experiment == "E05":
            parent = result


if __name__ == "__main__":
    main()
