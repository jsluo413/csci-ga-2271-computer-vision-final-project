# CSCI-GA 2271 Computer Vision Final Project

**NeuroMend** · Research project · Agent Track

When a neurite breaks into fragments, the closest two points may lie on the sides of neighboring branches. Can local shape tell us which branches go together and where to join them?

We compare distance-based reconnection with learned scores for candidate bridges. Across 3,244 reference edges in five cell-type-disjoint folds on FlyWire, the best model fixed 33 of the baseline's mistakes and introduced 26 new ones (+7 net; neuron-level bootstrap intervals for all three models include zero). That small gain did not establish a reliable advantage over the nearest-node minimum spanning tree. The follow-up experiments on this branch test how missing skeleton nodes, cut geometry, and competing attachment sites affect the result.

## Reconnecting visible surfaces

We trained on simulated FlyWire gaps and evaluated automatic trees at 68
reviewed locations on 59 Hemibrain neurons. Both attachment sites had to
fall within 1 µm of their references along the visible branches. Under the
stratified top objective the displacement network recovered 43 sites. Adding the local surface patches
raised that count to 61, with 19 corrections and one new error. Adding neighbor
shape to a model with neighbor positions led to one correction and one loss.

The Hemibrain development set includes cases selected for likely distance errors.
On 48 separate historical questions with a 0.5 µm tolerance, skeleton distance
recovered 45 sites and the Context model with the top objective recovered 44. These counts describe selected
attachments. Many other links on the reconstructed trees have no human label.

## Run the examples

Use Python 3.10 or newer. Run these commands from the repository root. After installation the examples run offline on CPU using the included decision tables.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m neuromend.demo
python -m neuromend.report
python -m neuromend.synthetic_corruption
python -m neuromend.displacement
python -m pytest -q
```

- `demo` compares two bridges on a six-node skeleton. The closest link is 1.0198 µm long. The direction penalty favors the 1.4 µm continuation. To use an SWC file in nanometers, run `python -m neuromend.demo neuron.swc --voxel-um 0.001`.
- `report` recomputes the December 10 table and candidate coverage experiment from [saved outcomes](data/README.md). It also checks that no cell-type group spans multiple folds.
- `synthetic_corruption` removes one or two slabs from a tube. In the double cut, the middle fragment has 42 vertices. At a 50-vertex threshold the skeleton omits that piece, so even a known pairing cannot be written back.
- `displacement` recomputes hit counts, corrections, losses and grouped intervals for [the matched ablations](data/README.md#matched-ablations). Use `--seed 701` for a single training seed.

### Reproduce the intermediate comparisons

| Run from the project root | Expected result |
| --- | --- |
| `python -m neuromend.transfer_score` | 28, 29 and 30 correct out of 31 supplied single choices |
| `python -m neuromend.whole_score` | Mixed Context selects 47 accepted fragment pairs and 43 sites out of 48 |
| `python -m neuromend.competition_writeback` | Adding competing sites raises simulated hits from 121 to 134 of 162, while historical hits fall from 43 to 42 |
| `python -m neuromend.hemibrain68` | At 1 µm the skeleton MST gets 41 and mean Context gets 62 of 68 |

The 62/68 result uses the mean objective. Use the top objective for the matched 43 versus 61 comparison above.

The [surface scorer guide](docs/reconnection.md) covers inputs, training tests,
label corrections, tree assembly and the distinction between ranking and
writeback. The [data guide](data/README.md) lists each evaluation denominator.

### Model tests (PyTorch)

```bash
python -m pip install -e '.[models,test]'
python -m neuromend.raw_skeleton_pilot
python -m pytest -q
```

The pilot fits a 5,713-parameter graph neural network on a single equal-distance fork. With PyTorch installed, `pytest` also runs short CPU training and prediction jobs for the two skeleton scorers (`S1`, `S1r`) and the joint-scene Transformer. Without PyTorch, the model tests skip.

## December 10 results

We used out-of-fold predictions on the FlyWire training partition. The five cell-type-disjoint folds contain 1,088 neurons with reference edges. An edge counts as correct if the model selects the right fragments and both attachment sites fall within 1 µm of the reference along their respective branches.

| Method | Site hits | Fixed | Broke | Net vs. distance |
| --- | ---: | ---: | ---: | ---: |
| Distance + minimum spanning tree | 2,862 | | | |
| S1, local skeleton | 2,859 | 13 | 16 | −3 |
| S1r, local skeleton and radius | 2,869 | 33 | 26 | +7 |
| Joint scene, fixed fragment pair | 2,867 | 28 | 23 | +5 |

Of the baseline's 382 misses, 74 involved the wrong partner and 308 involved the right partner at the wrong site. The joint-scene model takes mesh surface context and keeps the baseline's fragment pair fixed, so it can only change attachment sites. Reference sites come from an automatic skeleton, and neuron-level bootstrap confidence intervals for all three net changes (`[−14, 7]`, `[−8, 22]`, `[−9, 19]`) include zero.

A separate sample of 150 training neurons tested whether a suitable candidate was available within 10 µm. Keeping all eligible nodes raised coverage from 482 to 496 of 502 reference edges. Selecting the right candidate remains a separate problem.

## After the presentation

We checked whether a known connection could be written back to the skeleton, then varied the width, shape and location of synthetic cuts. To refit the conditional sampling weights from the included histograms, run the following with a fresh output filename:

```bash
python -m neuromend.corruption_fit --output trial-settings.yaml
python -m neuromend.corruption_recipe trial-settings.yaml local --n 5
```

The fit measures how closely the simulated shapes match observed shapes. The [surface experiments](docs/surface-sampling.md) compare the shapes of observed and simulated tips. We trained [four scorers](docs/surface-model.md) and checked what changes when we swap a neighboring fragment.

Run a small training and prediction check on CPU after installing the model dependencies.

```bash
python -m pytest -q tests/test_reconnect_v1.py tests/test_reconnect_mixed.py
```

The [reproduction guide](docs/reconnection.md) describes the inputs, corrected reference frame, group splits and mixed objective.

## Code and documentation

| Question | Implementation | Notes |
| --- | --- | --- |
| How does the baseline choose a tree? | [Skeletons](src/neuromend/skeleton_fragments.py), [direction costs](src/neuromend/tip_mst.py), [fracture & metrics](src/neuromend/fracture.py) | [Scoring rules](docs/scoring.md) |
| Can a graph model break a distance tie? | [Graph scorer](src/neuromend/raw_skeleton_pairs.py), [pilot](src/neuromend/raw_skeleton_pilot.py) | [Pilot and input arrays](docs/raw-skeleton.md) |
| How are sites and partners scored? | [S1 and S1r](src/neuromend/ladder_model.py), [joint scene](src/neuromend/site_model.py), [tree decoder](src/neuromend/ladder_eval.py), [candidate coverage](src/neuromend/candidates.py) | [Training and decoding](docs/model-training.md) |
| What do the surface patches add? | [Scorer](src/neuromend/reconnect_net.py), [tree projection](src/neuromend/competition_writeback.py), [paired evaluation](src/neuromend/displacement.py) | [Training and evaluation](docs/reconnection.md) |
| Can an oracle recover a missing piece? | [Mesh cuts](src/neuromend/synthetic_corruption.py), [writeback](src/neuromend/oracle_writeback.py), [replay eval](src/neuromend/corruption_heal_eval.py) | [Controlled examples](docs/writeback.md) |
| Which results can be verified offline? | [Fold report](src/neuromend/report.py), [calibration](src/neuromend/corruption_fit.py) | [Data definitions](data/README.md) and [experiment history](docs/experiments.md) |
| What was the earlier Hemibrain proposal? | [100 pilot IDs](data/pilot_ids100.txt) | [Archived Hemibrain pilot](docs/pilot/PLAN.md) |

## Repository provenance and scope

This repository brings together selected experiments from a private research workspace. Author dates on exported milestones follow the research records. Commit dates show when the public versions were assembled. We adapted the code and tests for standalone use. Some early files changed during development, so these commits preserve the order and scope of the experiments without claiming an exact source snapshot for every run.

The [skeleton training guide](docs/model-training.md) and [surface scorer guide](docs/reconnection.md) specify the prepared inputs for full runs. Large meshes, the split files and model weights remain external.
