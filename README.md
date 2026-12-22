# NeuroMend · Reconnecting neuron skeletons with local surface point clouds

CSCI-GA 2271 Computer Vision · Final Project · Agent Track

A broken neurite can lie closer to a passing branch than to its own continuation.
Given fragments of one neuron, can the shape of their surfaces help us choose
which fragments to join and where to attach them?

**Local surface patches improved recovery from 43 to 61 of 68 reviewed sites**
on a Hemibrain development set. Compared with a network using the displacement
between candidate sites, the local model corrected 19 errors and introduced one.
Most of the gain came from cases selected because distance might be misleading.

## Reproduce the main comparison

From the repository root, use Python 3.10 or newer. The comparison runs on CPU
and reads the [included decisions](data/README.md#matched-ablations).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m neuromend.displacement
```

Find the **Top displacement** and **Top Local** rows. The second table shows
paired corrections, new errors and 95% bootstrap intervals. Add `--seed 701`
to inspect a single training run. The default uses the three-seed ensemble.

## Where did shape help?

We trained on synthetic gaps in FlyWire neurons. At evaluation time we proposed
sites on the visible fragments, scored candidate links, built a spanning tree
and projected the selected endpoints onto the original skeleton nodes.

The table counts reviewed locations where the tree joined the accepted fragments
and placed both endpoints within tolerance, measured along each visible branch.
All learned models below use the same ranking objective.

| Method | V2 (1 µm) | mined1 (1 µm) | Hemibrain total (1 µm) | Historical review (0.5 µm) |
| --- | ---: | ---: | ---: | ---: |
| Nearest-node minimum spanning tree | 38/41 | 3/27 | 41/68 | 45/48 |
| Displacement | 35/41 | 8/27 | 43/68 | 41/48 |
| Local · adds both surface patches | 39/41 | 22/27 | 61/68 | 43/48 |
| Geometry · adds neighbor positions and fragment membership | 40/41 | 21/27 | 61/68 | 44/48 |
| Context · also reads neighbor surfaces | 40/41 | 21/27 | 61/68 | 44/48 |

V2 and mined1 together cover 68 sites on 59 Hemibrain neurons. We selected
mined1 for likely distance errors. It accounts for **14 of the 18 additional
hits** with Local. The Local model also has more trainable parameters than
the displacement network.

Adding neighbor surfaces to Geometry corrected one error and introduced
another. On the separate historical review, the nearest-node tree recovered
one more site than Context. These scores cover reviewed locations on the
resulting trees. Most newly added links have no human label.

The 62/68 results in the full output come from two other settings, a wider
Local model and a Context model trained with a mean ranking loss.

[Scoring and model inputs](docs/surface-model.md) · [Evaluation cohorts](data/README.md) · [Training and reproduction](docs/reconnection.md)

## Explore the experiments

| Question | Run from the repository root |
| --- | --- |
| How can a missing skeleton fragment prevent repair? | `python -m neuromend.synthetic_corruption` |
| What changes when reviewers supply two alternatives? | `python -m neuromend.transfer_score` |
| How often does the model find the right partner but miss the site? | `python -m neuromend.whole_score` |
| Does training on competing sites help on real and synthetic gaps? | `python -m neuromend.competition_writeback` |
| How sensitive are the Hemibrain scores to the attachment tolerance? | `python -m neuromend.hemibrain68` |

The [earlier FlyWire comparison](docs/experiments.md) motivated the focus on
attachment sites. Of 382 baseline errors, **308 joined the right fragments
at the wrong location**. Across 3,244 reference edges in five folds, the
best early scorer fixed 33 errors and introduced 26. Run
`python -m neuromend.report` to reproduce those counts.

## Run the tests

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

For the optional PyTorch checks, including a small training update from saved
inputs through prediction, run the full suite with the model dependencies.

```bash
python -m pip install -e '.[models,test]'
python -m pytest -q
```

The repository includes [sampling checks](docs/surface-sampling.md),
[controlled cuts](docs/writeback.md), small training examples and anonymized
decisions. Full training requires the original meshes, prepared arrays, graph
caches and splits described in the [reproduction guide](docs/reconnection.md).
The original fitted weights are external.

## Project history

This repository contains selected experiments from a private research workspace.
Author dates on exported milestones follow the research records. Commit dates
record when we assembled the public versions. We adapted the code and tests for
standalone use. Some early source snapshots were incomplete.
