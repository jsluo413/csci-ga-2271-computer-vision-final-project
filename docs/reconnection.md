# Surface scorer reproduction

Install `python -m pip install -e '.[models,test]'` from the repository root.
The tests below use constructed arrays, require no network or GPU at run time
and write the example checkpoint to a temporary directory.

```bash
python -m pytest -q tests/test_connection_dataset.py tests/test_reconnect_v1.py
```

The training test runs a Local optimizer update on a three-candidate event,
then scores all three rows. The other checks cover the four modes, masks,
endpoint order, rigid translations and rotation of the regression targets.

## Using prepared events

`connection_index.load_event(root, key)` reads a JSON line in
`bodies/<body>.jsonl` and the corresponding `bodies/<body>.npy`. The numeric
prefix of the key identifies the body. The reader test constructs both files.

| Field | Shape | Meaning |
| --- | --- | --- |
| xyz | K × 3 × 2 × 512 × 3 | Three draws per candidate, coordinates relative to the pair midpoint, float32 µm |
| centers | K × 2 × 3 | Surface centers translated by one shared event origin |
| pieces | K × 2 | Fragment indices local to the event |
| nb | 2K × 28 | Candidate-side indices, padded with −1 |
| rank | R × 2 | Verified positive and negative candidate indices |

Generate neighbors with `reconnect_graph.graph` on the visible mesh in its own
frame, before translating centers. It uses 12 within-piece slots along the
surface and 16 cross-piece slots within 4 µm. Combine inputs, targets and the
neighbor table as `Event(info, x, y, nb)`. Include `body` in info. The event reader now carries the original reference
index into `y["target"]` for each readable row. The reference controls weighting.
Keep each body and cell type in one partition.

`Packed` consumes the xyz array and subtracts the remaining side offset. Build
separate packs for training and review. `fit_model` takes a mode, seed, settings,
training pack, fresh output directory and pilot flag. `predict` returns one logit
and two xyz offsets per candidate, averaged across draws. Only geometry enters
the scorer. Unknown labels stay available for context with zero loss weight.

[Settings](../configs/reconnect-v1.json) specify 24 epochs, seeds 701–703,
AdamW, a cosine learning-rate schedule and event and edge limits. The loss
adds binary cross-entropy, twice the endpoint distance loss and the mean
softplus of negative minus positive logits within a reference. The run uses
one rotation and draw per event on each update. Full-scale training needs
the original body and type splits, mesh patches, pre-cut paths, candidate
records and graphs. Those data and fitted weights are outside this repository.

## Hold the middle position fixed

Run `python -m pytest -q tests/test_neighbor_shape.py`. Choose two well-separated
sites on the same source piece. Cross the two outer queries with the two
middle shapes to obtain four scenes. Both columns have identical fragment
counts, centers and neighbor indices for a given query. Compare each row's
outer link across columns with `neighbor_eval.margins`.

The original Context scorer ordered 298 of 598 queries correctly. A dedicated
fit on these blocks reached 547 with three seeds averaged, but seed 702 alone
reached 299. Removing neighbor shape tied all 598 comparisons. The test
isolates the influence of one visible neighbor in this controlled setting.

## Rebuild references before further training

Apply the [origin correction](surface-model.md#correction-to-the-pre-cut-reference-frame)
to the old windows. Recreate the fixed control list and graph cache in a fresh
directory. The crossed middle-shape blocks already used the stored origin.

## Mix ordinary events with crossed queries

`python -m pytest -q tests/test_reconnect_mixed.py` checks disjoint splits,
shared transformations, isolated messages and both gradients in an update.
Call `reconnect_hard.validate_partitions` on the block and event tables before
filtering. Pass a `neighbor_probe.Blocks` object to `fit_model` for positive
auxiliary weights. Each fit block participates once per epoch. All four
scenes share a rotation and draw, but only the outer link contributes to
the extra binary loss. Use the corrected supervision for ordinary events.

With auxiliary loss shares of 0%, 20% and 40%, Context ordered 301, 490
and 507 of 598 held-out queries correctly. We kept the planned [20% setting](../configs/reconnect-mixed.json).
The larger weight did not clearly improve the separate competition cases.

## Transfer to two supplied alternatives

With the weights frozen, `python -m neuromend.transfer_score` reads the
[recorded decisions](../data/alternatives.csv). Out of the 31 single-choice
questions, center distance gets 28 right, Local 29 and Context 30.
There are only three opportunities to improve over center distance here.
The two alternatives are supplied. Automatic search may miss both.

## From candidate scores to skeleton nodes

Run `python -m pytest -q tests/test_whole_neuron.py` for disconnected graphs
with competing sites, geometric completion and original node IDs.

1. `whole_inputs.RawNskForest` accepts xyz in µm, radii, edges indexed by
   array row and unique node IDs. Components are numbered by decreasing size.
2. Use each fragment pair with its negative link logit. Build connected groups
   of eligible pairs, then use `bridge_vertices` to link remaining groups.
   Keep the resulting geometric bridges separate from learned proposals.
3. `whole_decode.select` chooses proposal rows and verifies the completed tree.
   Add each offset to its corresponding center. `Snap` projects those points
   onto nodes within the chosen fragments. Preserve the original internal edges.
4. Lock the predictions before consulting the references. The original run
   needed the skeletonizer's vertex assignments. A nearest-vertex reconstruction
   assigned some vertices to the wrong piece. The array tests start with
   established fragment membership.

`python -m neuromend.whole_score` recounts reviewed sites. Across 34 reconstructed
neurons, 621 links were added. Only 48 locations on 28 neurons have usable
judgments. Context found the accepted pair 47 times and both sites 43 times.
Skeleton distance found 45 sites. Context fixed two errors and introduced
four. The original distance rule helped select these historical questions.
The saved results cannot estimate the accuracy of all added edges.

## Where does the training signal go?

Run `python -m pytest -q tests/test_model_audit.py` for a gradient check at
fixed weights. With one valid neighbor, softmax over keys always returns
one. The crossed-query term can train the value projection while both
query and key gradients are zero. The ordinary events have other neighborhoods.

A replay of 226 batches at the final weights gave a median ranking gradient
norm of 0.0011. Of 2,783 fit references with competing sites on the right
pair, only 20 had a nearer wrong site. These came from just 13 distinct cuts.

## More independent sites on the same pair

`connection_challenge.choose` joins per-neuron counts to the original partition,
excludes prior neurons and visits new types before repeating abundant ones.
The [expansion settings](../configs/competition-expansion.yaml) request 112 fit
and 30 review neurons. Choose the pool before inspecting cut outcomes. Use
`reconnect_sources.inventory` to check the split before filtering unlabeled
cases. The two audit tables live under `base/` and `more/` in the input root
and contain body, skeleton node count (`nsk`) and visible candidate count (`union`).

Run `python -m pytest -q tests/test_competition_expansion.py tests/test_reconnect_sources.py`
to check quota failures, repeatability, leakage and cache reuse using small
inventories. With the expanded data, nearer wrong sites occurred at 71 distinct
fit cuts across 54 neurons. Repeated widths at one cut count once.

## Compare two ranking losses

Run `python -m pytest -q tests/test_reconnect_competition_training.py` to
check weights, gradients, event reordering and warm-start enrollment.
Start with the mixed settings. Set `train.site_rank` to the site-rank
settings and the selected arm's `mode` (`mean` or `top1`). Pass the same
dictionary and `train.tie` to `Packed` using the `site_rank` and `tie`
keywords. Omit this dictionary for the original loss. Add one label
`kind` per row, such as `wrong_site`, plus the event's `key`, `arm`,
`body` and `proposal` in the metadata. The [ranking notes](surface-model.md)
explain the weights. The optimizer and event order are shared across arms.

The reader collects `target` and `label` from candidates with a valid slot,
using the same filtering as the point arrays. Run the example below to
write a tiny two-site dataset, reload it and check one gradient update
and prediction. Pass the full configuration to `fit_model` and only the
`train` section to `predict`.

```bash
python -m pytest -q tests/test_reconnect_competition_training.py -k file_to_ranked
```

## Fixed widths and projected links

Run `python -m neuromend.competition_writeback` for paired counts, with the
original mixed Context fit as baseline. The [two tables](../data/README.md#competition-and-writeback)
have separate denominators. The simulation uses the same 0.35, 0.65 and
1.00 µm widths regardless of the rival distance. All methods picked the
right fragment partner in the 162 verifiable simulations, so this comparison
mainly measures where the link lands.

| Context training | Historical sites / 48 | Simulated sites / 162 |
| --- | ---: | ---: |
| Mixed | 43 | 121 |
| More competing sites | 42 | 134 |
| More sites and stratified mean | 44 | 130 |
| More sites and stratified top | 44 | 130 |

One neuron missed all four simulated cuts even after expansion. The additional
training data corrected 14 sites and lost one in simulation. The historical
result fell by one. We retained both outcomes.

Use `python -m pytest -q tests/test_competition_holdout.py tests/test_competition_writeback.py`
to exercise exclusions, unknown winners and node projection. The training
examples require PyTorch. Recounting saved decisions requires only the base
installation. Candidate ranking uses verified alternatives. The tree still
lets an unverified proposal win.

## Hemibrain site checks

`python -m neuromend.hemibrain68` compares paired hits from fixed predictions.
The scorer only assigns a link to an option if both nodes are within
tolerance along their respective visible fragments. When both options
qualify, choose the one with the smaller maximum cable error. An exact
tie goes to the reference. Finding both options via different links does
not earn a hit. The tests use a folded branch to separate cable and
straight-line distance.

At 1 µm skeleton distance recovered 41/68 locations. The stratified mean
Context model recovered 62, with 41/41 on V2 and 21/27 on mined1. The wider
Local model with a top objective also reached 62. These two models differ in
more than the use of neighbor features. We scored selected locations on
automatically generated trees. Most added edges have no human label.

## Match the ranking objective when removing surface inputs

Use `python -m neuromend.displacement` for the ensemble or add `--seed 701`,
`--seed 702` or `--seed 703`. This reads the [paired decisions](../data/README.md#matched-ablations)
and [training settings](../configs/displacement.json) from the repository root.
It prints site counts and paired changes. The 95% intervals resample whole
neurons or cell-type groups 2,000 times with seed 721221. They describe the
observed cohort and do not estimate training variability.

`matched_config("dtop")` and `matched_config("dmean")` reuse the mixed training
settings, expanded candidates and corresponding ranking loss. For the
displacement mode the decoder gets two zero feature vectors, the relative
xyz displacement and its length. Neither point coordinates nor neighbor
features enter the score. Candidate generation and projection still use
visible geometry. The standard Local model adds both inputs and parameters.

The original model runs used PyTorch 2.9.1 on an L40. The portable checks
use CPU. `python -m pytest -q tests/test_displacement.py tests/test_paired_outcomes.py`
checks the input boundary, endpoint symmetry, individual seeds, prediction
file checksums and paired counts. Full retraining also requires the
unpublished training arrays, graph caches, enrollment files and the
original cut and skeleton-generation tools.
