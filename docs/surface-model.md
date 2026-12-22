# Scoring a possible reconnection

The input is one fragmented neuron. Its visible fragments keep their internal
connections. Two fragments can pass close to each other at several locations,
so keep the locations separate while scoring links.

1. A point encoder maps the surface around each candidate site to a feature vector.
2. A graph transformer lets each site read other visible sites, including sites
   on another fragment. A nearby third fragment could explain an apparent shortcut.
3. An edge decoder reads two features and their relative position. A connection
   has one score and two offsets, one for each side. Swapping the sites should
   preserve the score and exchange the offsets.

The sampling rule and neighborhood sizes still need a coverage check.
A tree can enforce connectivity once the links have scores. It cannot
resolve two equally plausible sites from the same fragment pair on its own.

## Which locations survive a sampling budget?

Pass candidate positions sorted by distance to `sampling_coverage.coverage`.
It computes expected coverage under sampling without replacement, optionally
reserving the nearest location on each distinct piece first. Near and far
refer to physical distance from the query. A covered piece can still have the
wrong attachment. Run `python -m pytest -q tests/test_sampling_coverage.py`
for direct enumeration on small pools.

## Which candidate pairs can we supervise?

First propose both endpoints from the visible fragments. Keep local measurements
in micrometres. Draw points uniformly by surface area. For cross-fragment context
reserve one position per piece while space permits, then sample remaining positions
uniformly. Only after freezing the proposals do we use the trajectory before the cut.

- `connection_reference.Branches` follows a degree-two path without traversing
  cycles. A reference needs one unambiguous crossing of each exposed surface.
- `connection_pairs.label` stores separate targets for the fragment pair and
  the particular sites. Require proximity to the assigned cut surface and a
  maximum anchor and center error of 0.35 µm. Wrong-site negatives require
  a separated end at least 0.72 µm away under both measurements.
- A link that skips a verified middle piece is a negative. An unresolved
  candidate keeps label −1. Its presence in a scene gives no negative gradient.
  The [thresholds](../configs/connection-dataset.json) control label assignment.

Run `python -m pytest -q tests/test_connection_dataset.py` for crossed surfaces,
ambiguous paths, candidate deduplication and ordering. The first two batches
contained 5,145 verified references, of which 5,071 had a positive proposal.

## A rival site or a third piece?

`scene_competition.alternatives` checks each end of a visible link for other
sites on its partner and for nearby third pieces. The 670 observed scenes have
no verified connection labels. A shorter rival alone cannot label an error.

In a separate control, remove one band or two on the same branch. Keep the
outer anchors fixed. A middle piece survives only in the second scene.
`scene_windows.matched_rows` accepts either endpoint order and requires
evidence for both links through the middle. The initial batch gave 499
matched controls, including 95 in the review partition.

Run `python -m pytest -q tests/test_scene_context.py` to check reversed anchors,
the middle-piece condition and a window crossing the interior of a large face.

## First scoring comparison

The four modes use the same candidate list. **Displacement** reads the vector
between surface centers and its length. **Local** adds the two centered point
patches. **Geometry** includes neighbor positions and fragment membership.
**Context** also reads neighboring point features. Each direction uses the
same decoder. We average the two logits and keep each side's predicted offset.

On 47 development references with verified alternatives, center distance, Local
and Context picked the correct site 43, 41 and 40 times. A third piece changes
the number of visible fragments in the 95 matched controls, so success on those
controls does not isolate surface shape. See [training and input data](reconnection.md).

## Correction to the pre-cut reference frame

The mesh window was centered on the transverse section centroid. The initial
reference calculation subtracted an interpolated point on the skeleton instead.
Use `connection_reference.patch_origin` to recover the stored window origin
before calling `Branches.crossing`. The regression test offsets the center
by 0.08 µm and checks both the intersection and the rejection of a bad frame.

We rebuilt the reference table separately. The point samples and candidate
order stayed fixed. Across 966 events, 4,253 candidates changed between known
and unknown, with no direct positive-to-negative or reverse flips. The corrected
batches have 4,940 covered references out of 5,018. The fixed control set
changed from 499 to 476 pairs and the review subset from 95 to 90.
The first scorer comparison above used the original labels.

## What should rank first within a fragment pair?

Compare verified right and wrong sites that share a reference. Compute the
gap of the nearest negative minus that of the nearest positive. A nearer
negative is hard. Of the other references, those within 0.1 µm are ambiguous.
Assign mass 0.5 to hard, 0.3 to ambiguous and 0.2 to easy, normalizing over
represented groups. Within each group average over neurons, cuts and variants.

The mean loss averages softplus of negative minus positive logits over
certified pairs. The top loss first takes the maximum score of each class.
The new term receives 40% of the ranking weight. Ordinary ranking retains
the rest, including bypass errors. Unknown proposals stay in the scene.
The [arm settings](../configs/reconnect-competition.json) keep the controls
separate. With the top objective the ranking gradient reached the query
and key projections in all 259 replayed batches.
