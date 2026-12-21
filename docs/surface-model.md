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
