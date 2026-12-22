# Experiment history

The dates below refer to research runs and the December 10 class presentation. This public package brings together selected implementations from those runs. Where a research revision is listed, it identifies the source version in the private development repository.

## Before the presentation

| Date in 2026 | Experiment | What changed |
| --- | --- | --- |
| Nov 3 | [Hemibrain pilot](pilot/PLAN.md) | Defined a 100-neuron pilot, a [data contract](pilot/DATA_CONTRACT.md) and a [glossary](pilot/GLOSSARY.md). |
| Nov 9 to 11 | Synthetic skeleton fractures | Tested scoring with known connections, then evaluated 14,213 labeled cuts. The generator, scorer and tests come from development revision `e5db6e8`. |
| Nov 13 to 19 | Skeleton-MAE & NSK loop prototype | Built 0.5 µm branch tokenization, token-capped crops (`skelmae.py`), and cyclic NSK graph decomposition with `on_loop` flags (`nsk.py`); reviewed FlyWire skeleton breaks. |
| Nov 23 to 30 | Candidate recall & controlled cuts | Measured candidate-pool recall (rising from 93.3% at one candidate to 99.4% at twenty within 10 µm), set the FlyWire cohort, and added `gap_range_um` interval filtering to `fracture.py`. |
| Dec 2 | Research pivot | Retired the Skeleton-MAE tokenizer and NSK loop-prep prototype (`fd9d505`) to focus directly on reconnection and attachment scoring. |
| Dec 3 to 6 | Distance and local shape | Compared node pairs, direction penalties and cut geometry (`41b4a7d`, `a6cd88c`). |
| Dec 7 | Raw skeleton pilot | Evaluated the graph scorer on 48 scorable cases, with a tighter 0.5 µm tolerance. The distance baseline scored 45/48 and the graph model scored 39/48. The [pilot](raw-skeleton.md) adapts the scorer from `869ba8b`. |
| Dec 9 to 10 | FlyWire comparison | Separated fragment choice from attachment error. Compared held-out predictions by cell type, then checked candidate coverage on a smaller sample. |

## December 10 presentation

A 6.017 µm bridge in Hemibrain neuron 849992080, gap 14, motivated the question. It illustrates a plausible failure. It has no independent label establishing an alternative attachment.

The [paired outcomes](../data/README.md) reproduce the three rows of the model comparison. The site-only row uses the combined readout of the joint-scene model. The original neuron-level bootstrap intervals for the net changes were [−14, 7], [−8, 22] and [−9, 19], respectively. All include zero.

A separate site-training experiment exposed an ambiguous label. Two fragments can meet at more than one location. When we assigned only one correct site to such a pair, a second valid crossing counted as an error. Excluding those pairs left 12,623 training scenes. That count belongs to the site experiment, separate from both the five-fold comparison and the 502-edge candidate sample.

## Follow-up experiments

**Can moving the endpoints fix a link?** We kept
the fragment pair chosen by the nearest-node tree and let each FlyWire
checkpoint move the two attachment sites. We evaluated the same 68 reviewed
Hemibrain locations for each checkpoint, with a 1 µm cable tolerance per end.
The baseline recovered 41. Nine of its 27 errors involved the wrong partner,
which moving the sites alone could not fix.

| Readout | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S0, combined head | 42 | 40 | 38 | 42 | 41 |
| S3, node head | 46 | 46 | 44 | 45 | 46 |

The folds identify training checkpoints. They share evaluation cases.
For example, S3 fold 0 corrected eight baseline errors and introduced three.
[Fixed-pair evaluation](../src/neuromend/fixed_pairs.py) checks the original
edge in either order and summarizes the paired changes.

**Do the exported links join tips?** We sampled 100
FlyWire v783 training neurons before inspecting the crossings. The
[SWC audit](../src/neuromend/flywire_swc_tips.py) takes a forest and one mesh
piece assignment per node. We removed all crossing edges simultaneously,
including the entry and exit edges of paths through unassigned nodes.

Of 314 direct edges on 57 neurons, 125 joined two tips, 126 joined one tip
and one higher-degree node, 60 joined two higher-degree nodes and three had
an isolated end. One neuron accounted for 10 of the 60. Removing one link
at a time would give 63 because some links share endpoints. Eight additional
paths through unassigned nodes were counted separately. The larger training
check found 834 of 4,714 direct edges with both degrees at least two. One of
2,094 mesh extractions failed even on retry.

Run the small examples from the repository root with the test dependencies.

```bash
python -m pytest -q tests/test_fixed_pairs.py tests/test_flywire_swc_tips.py
```

These tests use constructed inputs. The counts above come from the original
runs. The per-case predictions and mesh assignments stay in the research
workspace.

**Do the SWC links agree with the edit history?**
We revisited the same 100 neurons. Including the eight paths through
unassigned nodes brought the comparison to 322 crossings. We checked SWC
sample IDs against their row positions before tracing each path.

The [edit audit](../src/neuromend/edit_audit.py) replays additions and
removals in time order. Of 1,560 surviving edges, 1,425 could be mapped
to mesh pieces. Collapsing repeated edits between the same two pieces left
281 distinct cross-piece pairs. We kept repeated SWC crossings separate.
For an edit missing from the SWC, we looked for an unsupported SWC edge
whose removal would separate the two pieces joined by the edit.

| Evidence for an SWC crossing | Crossings | Interpretation |
| --- | ---: | --- |
| Same pair in the edit history | 259 | 14 still need a site check because the endpoint offset exceeded 2 µm |
| Candidate replacement | 12 | Three met the strict screen and nine remained possible alternatives |
| No comparable edit | 51 | 32 had local segmentation support and 19 lacked enough evidence |

The 12 alternatives came from nine neurons, including three from one
neuron. A candidate could be localized on the skeleton in 11 cases.
Each of those swaps preserved a connected tree even though the original
SWC link was shorter. These are review candidates. A matching piece pair
alone cannot establish the exact attachment sites.

[Comparison code](../src/neuromend/edit_compare.py) joins crossings and
observations on neuron and crossing number. The original run used
`site_um=2.0`. The strict screen requires one eligible replacement and
one supporting edit, complete mapping, and disconnected samples in a
shared volume with more than one hop in the segmentation graph. The
observations supply the maximum endpoint offset (`offset_um`), hop count
(`strict_hops`), six-neighbor connectivity (`strict_cc`), shared-volume
flag (`joint`) and unresolved mapping flag (`incomplete`).

The examples below exercise the graph and evidence rules offline. The
segmentation volumes and original edit histories stay in the research
workspace.

```bash
python -m pytest -q tests/test_edit_audit.py tests/test_edit_compare.py
```

**December 20.** The writeback test supplied the true fragment pairs on three training neurons. The default skeletons supported 16 of 20 single-slab pairs and 41 of 64 double-slab pairs. All 27 unwritten pairs had a missing endpoint mapping. Lowering the minimum piece size from 50 vertices to one let all 84 pairs be written back. This did not test partner selection. The [tube example](writeback.md) isolates that mechanism.

**December 21.** We compared narrow cuts and wider cuts at the same locations. The eight hard cases produced three site errors, three skipped middle pieces and two acceptable links. A separate calibration experiment used 143 training neurons. The supplemental review's mean total variation distance decreased from 0.354 to 0.266 for local cuts and from 0.389 to 0.343 for slabs. Residual differences in orientation and surface roughness remain.

## Checks during packaging

- The tree solver rounded tiny weights in its dense input to zero and dropped bridges between coincident nodes. The baseline now supplies a sparse matrix directly to the tree solver. An independent block search checks total tree cost.
- A missing parent ID larger than every SWC ID caused an out-of-bounds lookup. The loader now rejects missing IDs, duplicates and cycles before traversal.
- A replay that contained only controls produced a columnless table. A single-cut replay omitted the middle-piece field. Both cases now export summaries, and the original 207-attempt replay retained its five saved tables.

## Surface scoring

After the shape trials, we compared candidate pairs and built controls that
hold the outer endpoints fixed. The [scoring notes](surface-model.md) retain
the initial result and the subsequent coordinate correction. The mixed
training run used the corrected labels and a separate set of crossed queries.

## From reviewed alternatives to automatic trees

With a pair of options already selected, Context recovered 30 of 31 single
choices. Automatic reconstruction had to find the sites and the partner.
On the historical set, the first mixed Context model recovered 43 of 48
reviewed attachments, compared with 45 for skeleton distance.

Only 13 training cuts initially had a closer wrong site on the right fragment
pair. Expanding these to 71 improved recovery on simulated cuts but gave
mixed results on historical questions. The [writeback checks](reconnection.md#fixed-widths-and-projected-links)
keep both sets separate.

We reused 68 Hemibrain single-choice questions for development. Under one
ranking objective the displacement and Local models recovered 43 and 61.
The gain came from 19 corrections and one introduced error. Allowing Context
to read neighboring surface features corrected one Geometry error and lost
another. On the 48 historical questions Context still trailed skeleton
distance by one. The models have only been scored at reviewed locations.
