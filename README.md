# CSCI-GA 2271 Computer Vision Final Project

**NeuroMend** · Research project · Agent Track

When a neurite breaks into fragments, the closest two points may lie on the sides of neighboring branches. Can local shape tell us which branches go together and where to join them?

We compare distance-based reconnection with learned scores for candidate bridges. Across 3,244 reference edges in five cell-type-disjoint folds on FlyWire, the best model fixed 33 of the baseline's mistakes and introduced 26 new ones (+7 net; neuron-level bootstrap intervals for all three models include zero). That small gain did not establish a reliable advantage over the nearest-node minimum spanning tree.

## Run the examples

Use Python 3.10 or newer. The commands below run from the repository root. The first three examples need neither the original neuron data nor a GPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m neuromend.demo
python -m neuromend.report
python -m neuromend.synthetic_corruption
python -m pytest -q
```

- `demo` compares two bridges on a six-node skeleton. The closest link is 1.0198 µm long. The direction penalty favors the 1.4 µm continuation. To use an SWC file in nanometers, run `python -m neuromend.demo neuron.swc --voxel-um 0.001`.
- `report` recomputes the table below and the candidate coverage experiment from [saved outcomes](data/README.md). It also checks that no cell type group spans multiple folds.
- `synthetic_corruption` removes one or two slabs from a tube. In the double cut, the middle fragment has 42 vertices. At a 50-vertex threshold the skeleton omits that piece, so even a known pairing cannot be written back.

### Model tests (PyTorch)

```bash
python -m pip install -e '.[models,test]'
python -m neuromend.raw_skeleton_pilot
python -m pytest -q
```

The pilot fits a 5,713-parameter graph neural network on a single equal-distance fork. With PyTorch installed, `pytest` also runs CPU training and prediction checks for the two skeleton scorers (`S1`, `S1r`) and the joint-scene Transformer. Without PyTorch, the model tests skip.

## December 10 results

We used out-of-fold predictions on the FlyWire training partition. The five cell-type-disjoint folds contain 1,088 neurons with reference edges. An edge counts as a site hit if the model selects the right fragments and both attachment sites fall within 1 µm of the reference along their respective branches.

| Method | Site hits | Fixed | Broke | Net vs. distance |
| --- | ---: | ---: | ---: | ---: |
| Distance + minimum spanning tree | 2,862 | | | |
| S1, local skeleton | 2,859 | 13 | 16 | −3 |
| S1r, local skeleton and radius | 2,869 | 33 | 26 | +7 |
| Joint scene, fixed fragment pair | 2,867 | 28 | 23 | +5 |

Of the baseline's 382 misses, 74 involved the wrong partner and 308 involved the right partner at the wrong site. The joint-scene model takes mesh surface context and keeps the baseline's fragment pair fixed, so it can only change attachment sites. Reference sites come from an automatic skeleton, and neuron-level bootstrap confidence intervals for all three net changes (`[−14, 7]`, `[−8, 22]`, `[−9, 19]`) include zero.

A separate sample of 150 training neurons tested whether a suitable candidate was available within 10 µm. Keeping all eligible nodes raised coverage from 482 to 496 of 502 reference edges, showing that candidate ranking—not just pool coverage—remains a bottleneck.

## After the presentation

We checked whether a known connection could be written back to the skeleton, then varied the width, shape and location of synthetic cuts. To refit the conditional sampling weights from the included histograms, run the following with a fresh output filename.

```bash
python -m neuromend.corruption_fit --output trial-settings.yaml
python -m neuromend.corruption_recipe trial-settings.yaml local --n 5
```

The fit measures how closely the simulated shapes match observed shapes. We also trained [surface scorers](docs/surface-model.md) to rank links on simulated gaps. The [CPU training example](docs/reconnection.md) runs on constructed inputs.

See the [writeback example](docs/writeback.md) and [surface sampling checks](docs/surface-sampling.md).

## Code and documentation

| Question | Implementation | Notes |
| --- | --- | --- |
| How does the baseline choose a tree? | [Skeletons](src/neuromend/skeleton_fragments.py), [direction costs](src/neuromend/tip_mst.py), [fracture & metrics](src/neuromend/fracture.py) | [Scoring rules](docs/scoring.md) |
| Can a graph model break a distance tie? | [Graph scorer](src/neuromend/raw_skeleton_pairs.py), [pilot](src/neuromend/raw_skeleton_pilot.py) | [Pilot and input arrays](docs/raw-skeleton.md) |
| How are sites and partners scored? | [S1 and S1r](src/neuromend/ladder_model.py), [joint scene](src/neuromend/site_model.py), [tree decoder](src/neuromend/ladder_eval.py), [candidate coverage](src/neuromend/candidates.py) | [Training and decoding](docs/model-training.md) |
| Which results can be verified offline? | [Fold report](src/neuromend/report.py) | [Data definitions](data/README.md) and [experiment history](docs/experiments.md) |
| What was the earlier Hemibrain proposal? | [100 pilot IDs](data/pilot_ids100.txt) | [Archived Hemibrain pilot](docs/pilot/PLAN.md) |

## Repository provenance and scope

This public repository is a curated, self-contained export from our private research workspace, with large raw neuron meshes, full model weights, and working scratch notes omitted. Commits preserve original milestone author dates from the development repository, while commit dates reflect when this public release was assembled; full development history can be shared with course staff upon request.

Repeating the full FlyWire training runs requires the prepared neuron arrays and split tables described in [docs/model-training.md](docs/model-training.md).
