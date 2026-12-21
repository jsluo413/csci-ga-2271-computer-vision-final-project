# Can we tell real and simulated tips apart?

For each visible side, sample faces by area and then points uniformly within a face.
Reject points outside the observation ball. A triangle may cross the ball even
when its three corners are outside. The area and translation tests use this case.

Run `python -m pytest -q tests/test_surface_domain.py` with the test dependencies.
For an analysis without pytest, install `.[surface]`.

- `surface_center.refine` uses independent pilot draws to relocate two opposing patches.
- `surface_bank.clouds(patches, anchors, opt, rng)` accepts two pairs of vertex and
  triangle arrays, two xyz anchors in µm and a NumPy generator. Use the 0.72 µm radius and draw counts in [the settings](../configs/surface.json).
  The result has shape (3, 2, 512, 3) relative to the midpoint.
- `surface_features.describe` takes one draw and measures taper, surface roughness
  and the gap. Use the same frame and scale for both sources. Prefix its feature
  names with `pc_` before calling `surface_audit.scores`. Keep body, type group,
  scheme and sampling keys outside the feature matrix.

The type-disjoint check gave a source AUC of 0.836 for short opposed ends and
0.646 for flat gaps with the tree ensemble. A separate development trial lengthened
tapered ends. Their fraction rose from 13.5% to 27.1% against 27.0% in observed
patches, but the curvature discrepancy grew. These checks measure the appearance
of generated examples. The original surface bank stays outside this package.
