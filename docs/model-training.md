# Training the attachment models

The model tests create small arrays in a temporary directory. They run two CPU updates per model and check the saved predictions. They need no FlyWire downloads.

```bash
python -m pip install -e '.[models,test]'
python -m pytest -q tests/test_model_training.py
```

The full runs require precomputed arrays. The commands below assume the layout shown here, use the first of five folds and write to new directories. Run each fold from 0 through 4 for out-of-fold predictions. Use `--device cuda` on a compatible GPU. A small `--steps` value is useful for checking the data path.

```bash
python -m neuromend.ladder_model --config configs/ladder.json \
  --data data/ladder --split data/split.csv --rung S1 --fold 0 --output runs/S1-f0
python -m neuromend.ladder_model --config configs/ladder.json \
  --data data/ladder --split data/split.csv --rung S1r --fold 0 --output runs/S1r-f0
python -m neuromend.site_model --config configs/site-model.json \
  --data data/scenes --split data/split.csv --fold 0 --output runs/site-f0
```

The split CSV needs one row per neuron with `body` (integer ID), `group` (cell type or fallback group) and `split`. Only `train` bodies enter these runs. A seeded shuffle assigns whole groups to folds. Each run saves `run.json` with the actual body IDs, settings and step count, `model.pt` with the state dictionary and `log.csv` with losses. Training uses AdamW and a one-cycle schedule. Smoke runs of at most 20 optimizer updates use a constant rate. The inputs and geometry use micrometers.

## Candidate scores

S1 uses skeleton crops. S1r adds radius. Both place each crop at its own endpoint and rotate the gap axis into a common frame. The scorer averages both endpoint orders and starts with a zero correction. The cost is `distance + 3 * tanh(score)`. Two hinge terms compare the best acceptable link with competing sites and competing partners. A squared penalty limits the correction.

Under `data/ladder/`, supply `bodies.csv` with `body,gt_with_pos` and `bodies/<body>.npz` for each listed training body. The table counts references that have a positive candidate. Each NPZ uses these arrays.

| Arrays | Format |
|---|---|
| `ep_xyz`, `ep_frag` | Endpoint coordinates [E, 3] and fragment IDs [E]. |
| `ep_skel`, `ep_skel_n` | Padded crops [E, T, 8] and valid lengths [E]. Channels are relative XYZ, unit tangent XYZ, arc length and radius. |
| `c_a`, `c_b`, `c_d`, `c_label` | One row per candidate. Endpoint indices start at zero. The remaining columns contain distance and label. |
| `gt` | Rows of fragment A, sample ID A, fragment B, sample ID B. |

Candidate labels are 1 for acceptable, 0 for a wrong site, 2 for a wrong fragment pair and −1 for ignored. References on the same fragment pair share a training example. The default budget is 1,000 updates rounded to whole epochs. The held-out `scores.npz` contains one array per body in input candidate order. A tree decoder must choose one candidate per fragment pair and apply the minimum spanning tree step before scoring links.

## Site prediction on a fixed fragment pair

The joint scene model uses a Transformer over the six-channel node layout. Both sides share the midpoint of the nearest cross-fragment node pair. A surface loss targets the reference break point. The node loss rewards total probability on sites within 1 µm of the reference along the skeleton. The combined readout uses the node log probability and distance to the predicted surface location.

Place real scene archives in `data/scenes/*.npz`. Stack the following arrays over scenes. Use consistent padding across files and order node tokens by distance from the midpoint.

| Arrays | Format per scene |
|---|---|
| `body`, `frag`, `anchor_id` | One neuron ID, two fragment IDs and two nearest-pair sample IDs. |
| `nodes`, `n_nodes`, `nodes_id`, `nodes_cab` | [2, M, 6] with relative XYZ, radius, degree and distance to the other fragment. Store valid counts [2], sample IDs [2, M] and cable distances to the reference [2, M]. |
| `pts`, `n_pts` | [2, P, 10] with relative XYZ, surface normal, distance and unit direction to the opposite piece, plus valid counts [2]. |
| `ctx`, `n_ctx` | [C, 4] with relative XYZ and role (0 for A, 1 for B, 2 for other). Store one valid count. |
| `brk` | Reference break points [2, 3] in the same frame. |

The default run takes 4,000 steps. `pred_scenes.csv` gives sample IDs on each side for the node, surface and combined heads. A scene prediction can move the attachment sites on an existing link. The fragment pair stays fixed.

The trainers start at the prepared-array boundary. They do not generate or download benchmark meshes, reproduce the original hardware configuration or grade complete trees. The CPU tests verify model behavior on constructed cases. Reproducing a reported gain requires the matching arrays, all held-out folds and paired tree-level evaluation.

## Decode the tree

```bash
python -m neuromend.ladder_eval --data data/ladder \
  --scores runs/S1-f0/scores.npz --output runs/S1-f0/pred.csv
```

The original ladder export also stores `n_comp`, `ep_row`, `ep_id` and the baseline-candidate mask `c_heal`. For every fragment pair in increasing lexicographic order, supply fragment indices `h_i,h_j`, nearest endpoint rows `h_a,h_b`, sample IDs `h_a_id,h_b_id` and distances `h_w`. The decoder uses the best corrected candidate per pair, keeps the nearest link when a pair has no candidate, and finds a minimum spanning tree. The output score is the negative cost. A zero correction must recover the distance tree. Use the same correction bound in training and decoding.

The separate radius search in `candidates.py` checks the later joint-link proposal. Its default source is a degree-one node on a fragment with at least five nodes. It considers targets up to 10 µm away on other fragments. Apply `best_site_error` to the final candidate list to measure coverage. This search does not need reference labels.
