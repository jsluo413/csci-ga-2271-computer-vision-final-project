# Raw skeleton pilot

Can the shape of a visible branch break a tie between two nearby attachment sites? This CPU example uses NumPy and PyTorch. It trains a 5,713-parameter graph neural network on one hand-built cut in a 13-node skeleton.

Run from the repository root with NumPy and PyTorch installed.

```bash
PYTHONPATH=src python -m neuromend.raw_skeleton_pilot
PYTHONPATH=src python -m unittest discover -s tests -p 'test_raw_skeleton_pairs.py'
```

Node 3 is exactly 1 µm from both nodes 4 and 12. The branch continues straight through node 4. Node 12 belongs to the returning arm of a bend. A successful run prints one distance tie, one model win and a lower final training loss. The example checks whether the ranker can fit that single contrast. It provides no estimate of generalization.

## What the model sees

Each node starts with a learned scalar state and zero vectors. Three message layers propagate information along surviving edges in both directions. A proposed bridge enters only when scoring its endpoints. The head uses symmetric combinations of the endpoint states and their projections onto the proposed bridge. Exchanging endpoints or applying a rigid motion preserves the score.

The cost is Euclidean distance plus a learned correction bounded by 3 µm. A distance gate attenuates corrections on short gaps. The loss favors a lower cost for the labeled link and penalizes a shared offset on the two corrections. Each forest has equal weight in an update.

## Training on prepared contrasts

Supply one NPZ archive per training forest to replace the toy example.

```bash
PYTHONPATH=src python -m neuromend.raw_skeleton_pilot train/*.npz --save raw.pt
```

| Array | Shape | Meaning |
| --- | --- | --- |
| `xyz` | N × 3 | Visible node coordinates in µm |
| `parent` | N | Zero-based parent rows, with -1 for each root |
| `contrasts` | M × 4 | Positive endpoint rows followed by competing endpoint rows |

The command accepts the mined forest format from the December 7 pilot. It reports training ranks and can save a state dictionary. The original experiment used 605 contrasts across 27 forests from nine training types, paired with a descriptor-based MLP on the same contrasts. Its separate blind evaluation used 48 scorable cases at 0.5 µm per end. The graph model scored 39/48, the matched MLP 44/48 and the distance baseline 45/48.

This portable version keeps the graph scorer and ranking objective. Repeating the blind evaluation would also require the original forest selection, hard-negative mining, frozen models, whole-tree decoding and blind labels. The historical scores above come from the experiment record.
