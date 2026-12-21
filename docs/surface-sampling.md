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

## Fit terminal profiles

`cap_profiles.ray_heights` measures the first hit of each ray in the local
frame. Fit angular harmonics on each ring with `coefficients`. Keep missing
rings unknown. Blend the two profiles together within each donor pair and
exclude donors in the target cell type.

`python -m pytest -q tests/test_cap_shape.py` checks a sloped surface, missing
rays, a prescribed harmonic, donor exclusion and the orientation of two-sided
cut masks. The masks are standalone geometry. The tube example still uses
flat planes.

At matched development sites, the local source classifier AUC fell from
0.827 to 0.721. On wider gaps it changed from 0.700 to 0.696. These paired
measurements use a different sample from the earlier type-disjoint check.

## Plan attempts and count usable examples separately

`mix_survey.overlap` matches observations by both ends, allowing a reversed
pair. Each neuron with observations gets one vote in `shares`. Splitting
overlaps evenly gave a target of 60.1% local examples among accepted samples.
Given the measured yields, `mix_recipe.quotas` assigned 53.6% of attempts
to local cuts. This estimate depends on the two detection rules.

Run `python -m pytest -q tests/test_simulator_mix.py` to reproduce the
calculation on a hand-checkable pool. Include unsuccessful attempts in the
fit and restrict the draw to pre-cut variables. In 3,665 fresh attempts 573
passed screening. The within-family adjustment did not consistently improve
agreement, so we kept the existing within-family parameters.
