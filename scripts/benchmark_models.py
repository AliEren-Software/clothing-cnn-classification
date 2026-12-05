"""Benchmark the registry in one clean runtime."""
import argparse

from src.benchmark import benchmark_registry
from src.utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=ROOT / "configs/benchmark_registry.json")
    parser.add_argument("--output", default=ROOT / "reports/benchmark")
    args = parser.parse_args()
    frame, missing = benchmark_registry(args.registry, args.output)
    print(frame.to_string(index=False))
    for key, reason in missing.items():
        print(f"{key}: {reason}")


if __name__ == "__main__":
    main()
