"""Run distance and orientation baselines on a small forest or one SWC file."""

import argparse
from pathlib import Path

import numpy as np

from .skeleton_fragments import fragments_from_parent, load_fragments
from .tip_mst import tip_forests


def example():
    xy = [[-3, 0], [0, 0], [1, 0.2], [1, -1], [3, 0], [1.4, 0]]
    return fragments_from_parent(
        np.column_stack([xy, np.zeros(6)]), np.full(6, 0.1), [-1, 0, -1, 2, 3, 4]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swc", type=Path, nargs="?")
    parser.add_argument(
        "--voxel-um", type=float, default=1.0, help="micrometers per input coordinate unit"
    )
    parser.add_argument("--penalty-um", type=float, default=1.0)
    args = parser.parse_args()
    f = load_fragments(args.swc, args.voxel_um) if args.swc else example()
    distance, orientation, _, n = tip_forests(
        f.xyz, f.comp, f.neighbors(), lookback_um=1.0, penalty_um=args.penalty_um, pair_block=65536
    )
    print(f"{f.n_comp} fragments, {n} cross-fragment node pairs")
    print("method,row_a,row_b,gap_um,cost_um")
    for method, result in [("distance", distance), ("orientation", orientation)]:
        for a, b, cost in result:
            gap = np.linalg.norm(f.xyz[a] - f.xyz[b])
            print(f"{method},{a},{b},{gap:.4f},{cost:.4f}")


if __name__ == "__main__":
    main()
