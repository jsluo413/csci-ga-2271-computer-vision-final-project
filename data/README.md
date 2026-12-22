# Saved outcomes

Both CSV files contain measurements from the December 10 FlyWire runs. They let a reader recompute counts without loading meshes, model weights or reference node identities. Run `python -m neuromend.report` from the repository root.

## Five-fold comparison

`flywire_folds.csv` has one row for each of the 1,088 neurons in the training partition with at least one reference edge. The full sample had 3,000 neurons, including 2,094 in training. Folds are disjoint by cell type or its fallback group. The group numbers in this file are local labels.

We aligned the distance, skeleton, radius and joint-scene evaluations by body, both fragments and both reference nodes. All four sets of 3,244 keys matched exactly. Each skeleton prediction came from the fold that held out its neuron. We checked that the joint model preserved the baseline pair decision. Then we counted outcomes by neuron and removed the original IDs.

| Column | Unit |
| --- | --- |
| `fold`, `type_group` | Held-out fold and the grouping key for splitting |
| `edges` | Reference edges for this neuron |
| `partner`, `heal` | Baseline hits on partner and site, respectively |
| `*_fixed`, `*_broke` | Baseline misses converted to hits and baseline hits converted to misses |
| `*_hits` | Model hits independently counted from per-edge outcomes |

For each model, hits must equal `heal + fixed - broke`. Divide the summed net by the total number of reference edges to get the change in the hit rate. The table uses a tolerance of 1 µm along each branch. The labels are automatic projections from another skeleton. Uncertainty in a projected attachment can change a site's score.

## Candidate sample

`candidate_errors.csv` contains 502 reference edges on 150 training neurons. Each row gives the smallest attainable maximum endpoint error along the branches for a nearest-node pool and the larger all-node pool. The search radius was 10 µm. The `neuron` column is a sample-local index. Do not join these indices to rows in the fold table. The best available candidate can still lose when the model ranks links.

## Other files

`example_gaps.csv` is a four-row artificial test input. `pilot_ids100.txt` belongs to the earlier Hemibrain proposal. Neither file contributes to the FlyWire counts.

## Simulator calibration

`calibration.json` contains sufficient statistics for fitting the sampling policy, with no neuron identifiers or surface coordinates. Each family has a grid of widths in micrometers and interventions. For slab removal the interventions are lateral shifts in micrometers. For a local cut they are shape categories.

Each row of the response matrix corresponds to one width and intervention, with width as the outer index. The last column is the strict detection rate per attempt. The other columns contain histogram bin masses per attempt. `bins` gives the exclusive end of each histogram. Dividing the weighted masses by the weighted detection rate accounts for interventions that rarely pass observation screening.

The target assigns equal weight to each observed neuron. The fit uses 73 simulated neurons. The internal review and supplemental review contain 27 and 43 other simulated neurons. The three sets have no overlapping simulated neurons and both review arms use the same held-out target distribution. All are internal to the training partition. Empty trials contribute to the attempt denominator. Grazing is an unbroken control and does not enter the local intervention mixture.

```bash
python -m neuromend.corruption_fit --output trial-settings.yaml
python -m neuromend.corruption_recipe trial-settings.yaml local --n 5
python -m neuromend.corruption_recipe trial-settings.yaml slab --n 5
```

Choose a new output name if the YAML already exists. The first command minimizes squared histogram differences with a quadratic penalty on the logits. It reports mean total variation distance across five histograms. Lower values mean the measured shape distributions agree more closely. The fitted weights describe settings conditional on a chosen family. They cannot infer how often each family occurs naturally.

## Two supplied options

[alternatives.csv](alternatives.csv) gives the two-option predictions on 60
historical questions. Each row uses a table-local neuron number. X and Y
are the two original options in their displayed order. We ran the frozen
scorers before joining reviewer choices. Distance compares surface centers.
Use `python -m neuromend.transfer_score` to count decisions and ties. Only
31 rows have one acceptable answer. Another 17 accept either choice and 12
are uncertain. The separate set of 202 unanswered questions contributes
no labels or predictions to this file.

## Historical sites after tree assembly

[historical.csv](historical.csv) contains one binary decision per method and
reviewed site. The body numbers are local to this table. `nsk_distance` is
the all-node skeleton MST. `distance` uses visible surface centers. The model
columns require both the accepted fragment pair and the two sites within
0.5 µm along their respective branches. `context_partner` checks only the pair.

## Competition and writeback

[Historical](competition-real.csv) and [synthetic](competition-synthetic.csv)
rows record paired site hits at 0.5 µm. Each body and group number is local
to its table. A group is a neuron in the historical data and a cell-type
group for simulated cuts. The three widths can repeat one cut. Columns give
all-node skeleton distance, mixed Context before expansion, expansion with
the original loss, and the stratified mean and top objectives.

The synthetic set started with 546 attempts. We retained 162 with verifiable
paths, including 16 without a positive candidate. Another 355 lacked a
verifiable reference and 29 failed. The ranking subset needs both positive
and wrong-site alternatives and has 146 comparisons.

## Hemibrain development questions

[hemibrain.csv](hemibrain.csv) contains 68 single-choice locations on 59
neurons, each counted once at 1 µm and once at 0.5 µm. The 41 V2 questions
and 27 mined1 questions were reviewed separately. Mining deliberately
enriched cases where distance might fail. We now reuse both sets for
development. Earlier notes about freezing the questions refer to how we
handled the earlier runs.

For each method a one means that only the accepted option was recovered.
The two tolerances apply to the same trees. The anonymized body index
is stable across tolerances within this file. Original surface and node IDs
are omitted. Use `python -m neuromend.hemibrain68` to recount by source.

## Matched ablations

[paired.csv](paired.csv) is a wide table of binary outcomes from the frozen
experiments. Compare methods **within the same row**. Each dataset has a block
for each of three training seeds and a separate ensemble block. The reference
rules repeat in those blocks for pairing. The ensemble averages raw logits and
offsets across draws and seeds before tree selection. Do not average the
per-seed hit columns or pool the rows across seed blocks.

| Dataset | Rows per block | Score and resampling group |
| --- | ---: | --- |
| hb1.0 | 68 | Hemibrain at 1 µm, grouped by neuron |
| hb0.5 | 68 | The same trees at 0.5 µm, grouped by neuron |
| t030 | 48 | Historical review at 0.5 µm, grouped by neuron |
| rank | 146 | Best verified positive beats the best certified wrong site, grouped by type |
| writeback | 162 | Synthetic attachments at 0.5 µm, grouped by type |

Body and group are local integer codes within a dataset. Subset records
the question source, historical dataset or width. No skeleton MST value
exists for within-pair ranking. The empty field is intentional.

`distance` uses the surface centers and `nsk_distance` uses all skeleton nodes.
`baseline` is the earlier mixed Context run. `dtop`, `local`, `equal_local`,
`geometry` and `top1` use the stratified top objective. `dmean` and `weighted`
are the displacement and Context models with the mean objective. The
[recount](../src/neuromend/displacement.py) prints their names and denominators.
Full training requires separate input arrays.
