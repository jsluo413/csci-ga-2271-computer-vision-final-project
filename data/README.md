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
