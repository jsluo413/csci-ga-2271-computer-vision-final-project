# Can a known connection be written back?

An oracle supplies the correct pairs of cut surfaces. The experiment asks whether each surface can be mapped to a node of its own fragment, then whether the two nodes can be linked without a cycle. A missing node can prevent a correct connection even when the partner is known.

Run the small CPU example from the repository root with NumPy and SciPy installed.

```sh
PYTHONPATH=src python -m neuromend.synthetic_corruption
PYTHONPATH=src python -m unittest discover -s tests -p 'test_writeback_simulation.py' -v
```

## Expected output on the tube fixture

Each fraction counts written bridges over known pairs. The three methods share the same visible skeleton.

| Removed sections | Minimum vertices to seed a component | Visible pieces | Nearest | Vertex vote | Geodesic vote |
|---|---:|---:|---:|---:|---:|
| Single | 50 | 2 | 1/1 | 1/1 | 1/1 |
| Double | 50 | 3 | 0/2 | 0/2 | 0/2 |
| Double | 1 | 3 | 2/2 | 2/2 | 2/2 |

The double cut leaves a middle piece with 42 vertices. At the threshold of 50 it has no skeleton nodes, so neither bridge can be written. The threshold of 1 restores both links on the same cut mesh. This control tests representation coverage. It does not measure automatic partner selection or justify lowering the threshold on real neurons.

## How the example works

1. `synthetic_corruption.cut` clips a closed, four-micrometre octagonal tube at the slab planes, then seals each section with a flat cap. The single gap is 0.12 µm wide. The double cut removes two bands of 0.08 µm and retains 0.12 µm between them.
2. `tube_skeleton` fits a straight axis to each visible component that passes the threshold. It accepts only the observed mesh and the threshold. `Mesh.save` stores only coordinates `V` and triangles `F`.
3. After skeleton extraction, `reference_caps` intersects the original centreline with each plane. It requires one crossing per plane and checks that the crossing lies inside a cap triangle. Missing and ambiguous references raise an error.
4. `oracle_writeback.map_caps` maps each cap to an existing node. The nearest rule uses the area-weighted cap centre. The vertex rule splits each cap triangle's area among its three vertices and sums the mass assigned to each node. The geodesic rule uses incident triangle area and weights it by `exp(-distance / 0.15)` within 0.5 µm of the cap along mesh edges.
5. `writeback` returns a decision for every known pair. Add only edges marked `written`. An `unmapped` endpoint has index -1. A `cycle` decision means the endpoints already share a tree.

## Scope

This is a portable subset of the slab and writeback experiments. The fixture uses one convex section per plane and a straight-axis skeleton. It does not reproduce full neuron skeletonization, soma filtering, curved branch matching, SWC export or the large mesh experiments. To use the mapping rules with a different skeletonizer, supply a `Skeleton` with zero-based node indices, an acyclic edge list and a vertex-to-node assignment. Unassigned mesh vertices use -1.

## Replay saved predictions

`neuromend.corruption_heal_eval.evaluate(run, config, output)` scores synthetic paths from previously reconstructed skeletons. Each row of `events.csv` names a batch and a key. The run directory contains `predictions/<key>.npz` for the visible skeleton and `predictions/<key>.added.npy` for the predicted bridges. Each batch directory contains `reference/<key>.json` with the cut surfaces, piece IDs and path status. The reference loads only in evaluation. Pass a fresh output directory to keep the input tables intact.

```python
from pathlib import Path
from neuromend.corruption_heal_eval import evaluate

settings = {
    "inputs": {"example": Path("data/batch")},
    "window_um": 0.35,
    "map_limit_um": 1.0,
    "cable_um": 1.0,
}
summary = evaluate(Path("runs/predictions-run"), settings, Path("runs/replay"))
```

The paths above illustrate the input layout. For a runnable fixture, use `python -m pytest -q tests/test_corruption_heal.py`. The tests build the input files in a temporary directory, score a pair with a deliberately misleading Euclidean gap and check all five output tables. No hard cases produce a header-only paired table. A single cut leaves the middle-piece field empty. A missing required control remains an error.

The recorded replay contained 207 attempts, 189 usable reconstructions and 230 scorable paths. Of eight deliberately selected hard cases, three missed the attachment site, three skipped the middle fragment and two remained within 1 µm. All six distinct narrow controls passed. These cases came from three locations on two neurons. They cannot estimate a population error rate.
