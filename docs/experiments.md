# Experiment history

The dates below refer to research runs leading up to the December 10 class presentation. This public package brings together selected implementations from those runs. Where a research revision is listed, it identifies the source version in the private development repository.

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

## Checks during packaging

- The tree solver rounded tiny weights in its dense input to zero and dropped bridges between coincident nodes. The baseline now supplies a sparse matrix directly to the tree solver. An independent block search checks total tree cost.
- A missing parent ID larger than every SWC ID caused an out-of-bounds lookup. The loader now rejects missing IDs, duplicates and cycles before traversal.
