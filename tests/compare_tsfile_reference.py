"""Compare direct-flight inputs to reference arrays produced by the original release."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_provider.pneuma_files import FORECAST_ANCHORS, SUBSETS
from data_provider.pneuma_tsfile import read_pneuma


def check(folder, subset, batch):
    path = folder / subset / "qar_compact_shiftN80.npz"
    with np.load(path, allow_pickle=False) as reference:
        if set(reference.files) != set(batch):
            raise AssertionError(f"{path}: fields differ: {set(reference.files) ^ set(batch)}")
        for field in reference.files:
            np.testing.assert_array_equal(batch[field], reference[field], err_msg=f"{subset}/{folder.name}/{field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True, help="Original compact directory")
    parser.add_argument("--datasets", nargs="+", choices=SUBSETS, default=SUBSETS)
    parser.add_argument("--anchors", nargs="+", choices=FORECAST_ANCHORS, default=FORECAST_ANCHORS)
    parser.add_argument("--history", nargs="*", type=int, default=[2, 3, 5, 8, 12])
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--normal-history", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    total = 0
    for subset in args.datasets:
        def inputs(**options):
            return read_pneuma(args.raw_root, subset, max_per_class=args.max_per_class, **options)
        check(args.reference_root / "classification", subset, inputs())
        total += 1
        for anchor in args.anchors:
            check(args.reference_root / "forecast_segments" / anchor, subset, inputs(anchor=anchor))
            total += 1
            for n in args.history:
                folder = args.reference_root / "context60" / f"hist{n}" / anchor
                check(folder, subset, inputs(anchor=anchor, history=n, normal_history=args.normal_history))
                total += 1
        print(f"{subset} passed ({total} configurations checked)", flush=True)


if __name__ == "__main__":
    main()
