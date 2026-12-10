> **Archived pilot, November 2026.** This document records the original Hemibrain proposal. See the [current project](../../README.md) for the implemented experiments.

# Data & Evaluation Contract (`docs/pilot/DATA_CONTRACT.md`)

> **Contract:** ground-truth data schema, synthetic fracture rules, unified model I/O, and evaluation metrics. Every method is scored by one benchmark against these definitions, so a silent change would make past and future results incomparable. Changes to settled sections, and to the evaluation scripts that implement them, are proposed as a diff and reviewed before merging. Sections marked **OPEN** are still being designed.

**Review status (2026-11-02):** R1 (input randomization), R2 (output schema), and R4 (neuron-level success, with the class-specific edge conditions below) are confirmed. **Proposed 2026-11-03, pending review:** v1 purpose statement (§2.3), difficulty fields on synthetic-cut records with per-stratum reporting (§2.6, §4.3), and optional `score` on predicted sites and connections (§3.2, backward compatible with R2). R3 (matching) requires a separate design review before it is settled. Other **OPEN** entries name unresolved configuration or procedure choices; no default values are implied.

## 1. Raw Data Sources & Coordinate Frames
- **Source Path:** `<dataset-root>/`
  - **Full-Res Meshes:** `mesh_cleaned/` (cleaned, full-resolution neuron surface meshes; OBJ, vertices in µm).
  - **Skeletons:** NSK format, generated from the meshes by `neuromesh` (`skeleton_to_nsk()`): a graph (`sample`, `x`, `y`, `z`, `r`, `segment_start`, `segment_end`; 1-based ids) that may contain loops, not an SWC tree. Not yet generated for this project. Why: NSK is the format FlyBrainLab, neu3d and neuroarch already consume, it shares the meshes' µm frame, and a graph can represent anatomical loops that an SWC tree cannot; hemibrain's official SWC skeletons come from a different pipeline than the meshes we cut.
- **Coordinate System & Units:** every representation (mesh vertices, NSK `(x, y, z, r)`, sampled point clouds) is in **µm**, the native unit of `mesh_cleaned/`. Inputs in other units (e.g. `synapses_all.csv`, 8 nm voxels: `µm = voxel * 0.008`) are converted inside the data loader, with an assert on the expected unit, before any geometric computation.

## 2. Synthetic Fracture Generation and Ground Truth

### 2.1 Ground-truth authority

Ground truth comes only from our own synthetic cuts. neuPrint `heal_skeleton` supplies no positive, negative, or partner label. **Why:** it deterministically pairs pieces by shortest distance; those guesses are plausible at slab seams and unreliable elsewhere. Historical heal-edge measurements below are priors for fracture generation only.

### 2.2 Source neurons and pilot set

- **Sources:** any body in `mesh_cleaned/`, including intact and broken neurons. Classify the source mesh after `neuromesh.weld` (exactly coincident vertices) with `neuromesh.connected_component_labels` (edge connectivity): one component = intact; two or more = broken. Intact says nothing about truncation at the hemibrain volume boundary. **Why:** this gives a reproducible definition tied to the input mesh.
- **Pilot:** the 100 ids in `data/pilot_ids100.txt`, selected by `random.Random(100).sample` from the sorted `drc_0.4` list; load their full-resolution OBJ meshes from `mesh_cleaned/`. **Why:** keep the first generation/evaluation pass fast, then scale up.
- **Sample facts:** source component counts range from 1 to 138, median 10; 10 neurons are intact and four have two components. Median face count is 0.35 M for intact versus 1.48 M for broken neurons. **Why both groups:** intact-only selection would bias the benchmark toward smaller neurons. Evidence: the 2026-10-26 connected-component survey of these 100 neurons (`cc_obj_vs_drc`).
- **Fragments:** retain all pieces after cutting, including source components receiving no cut. **Why:** the task receives the whole neuron's available geometry, including the ambiguities of real breaks.
- **OPEN — `two_cc_policy`:** handling of two-component neurons is deferred to implementation; a detached soma is a hypothesis, not a label. Inspect the four pilot cases and record component sizes, geometry and soma evidence before proposing the policy. In hemibrain SWCs the root is not the soma, and in about 43 % of neurons the soma is a small piece detached 10–75 µm from the arbor. **Why:** a detached soma must not silently become either a labelled negative or a synthetic connection.

### 2.3 v1 cut rules

All v1 cuts produce two `type = end` break sites that are each other's partner.

**Purpose of v1:** validate the generator, GT records and evaluator end to end, not compare recovery methods. Seam-only locations, branch clearance and end-to-end cuts make v1 the easiest break class, so a geometric baseline is expected to score near the ceiling; method comparisons wait for v2 and the difficulty strata in §2.6.

| Constraint | Rule | Why |
| --- | --- | --- |
| Location | Eligible neurite crossings lie on one of the 12 slab-seam x planes: 21.05, 42.09, 63.34, 84.79, 105.83, 127.20, 147.90, 169.72, 192.43, 214.82, 238.10, 258.92 µm. Store the plane list as `seam_x_um` in config. | In the 2026-10-26 `port_z` survey, 43 % of heal_skeleton ports lie within ±1 µm of these planes versus 10 % under the null. This is a location prior, not GT. |
| Branch clearance | No cut within δ of a branching point (distance convention OPEN in `delta_rule`); verify that each accepted cut produces the required two end sites. | v1 evaluates end-to-end recovery; junction cuts need the separate side-break survey. |
| Gap | Draw gap length from a measured real-gap distribution (`gap_length_source`, OPEN below). | The gap distribution should reflect observed scales, including near-zero gaps and the long tail. |
| End surface | Cap cut ends as closed domes; select `capping_method` after comparing end shapes (OPEN below). | Real break ends are closed and share end shapes with natural terminals; an open rim or flat artificial cap can reveal the cut. `mesh_cleaned` is already welded and closed with a uniform 0.059 µm remesh, so real breaks appear as domes with no vertex-density cue. |
| Sampling | Per neuron, sample a fixed fraction (`cut_fraction`, OPEN) of seam crossings; keep `seed` and all sampling choices in config. | Cut exposure must be controlled and reproducible across methods. |

v2 must cover the remaining 57 % of ports off these slab seams. **Why:** this covers the other observed locations and removes the v1 shortcut that synthetic breaks lie on known x planes. Side-type cuts await the side-break/junction survey; they are outside v1.

### 2.4 End labels

Apply the shared end-finding procedure (§2.5) to every fragment, then assign evaluator-only labels:

| Source class | Labels | Why |
| --- | --- | --- |
| Intact | `synthetic break site`, `natural terminal`, or `ignore` for ends near the volume boundary. | Synthetic cuts are known, and the remaining interior ends belong to the connected source; boundary truncations should not count as negatives. |
| Broken | `synthetic break site` or `unlabeled`. | Other ends may be natural terminals or real breaks; their local shapes do not distinguish them, and heal_skeleton cannot supply GT. |

The source mesh's own breaks and connections carry no labels. The volume-boundary geometry, ignore distance and label precedence for a synthetic cut near that boundary are **OPEN** (§2.7).

### 2.5 Shared centre, region and direction

- **Centre:** one end-finding procedure locates each end from that fragment's geometry; it never uses the cut location to find the centre. **Why:** synthetic ends, real break ends and natural terminals need the same ruler. The evaluator can associate a geometry-detected end with synthetic-cut provenance to assign GT, while keeping that provenance out of the method input.
- **Region:** for centre c on fragment F, let `R(c, δ) = {v in vertices(F) : d_geodesic,F(v, c) ≤ δ}`. The centre-selection and geodesic implementations are **OPEN** (§2.7). **Why:** a shared local surface region makes synthetic/real regions comparable and keeps training and test GT consistent.
- **`end_direction`:** measure along the end using per-bin centroids from fragment geometry; the complete procedure and its knobs are **OPEN**. **Why:** a fixed 2 µm PCA axis fails on bent and bulbous ends.
- **Connecting direction:** derive it from the partner's attachment point; do not store it as `end_direction`. **Why:** the geometric direction of one end and the direction toward its partner are different quantities.
- **Generator self-check:** every synthetic cut end must be found by the shared procedure. A miss is a generator/procedure bug and must be reported and resolved before including that sample. **Why:** otherwise the benchmark's own end labels are incomplete.

### 2.6 Evaluator-only logical records

These records specify the information required, independently of serialization format. All ids resolve within one neuron; all positions use the §1 frame and µm. The evaluator retains the mapping between final fragment vertices, cut provenance and these records. **Why:** methods need a common scoring target without access to cut metadata.

| Record | Fields and meaning |
| --- | --- |
| Source | `neuron_id`, `source_class` ∈ {`intact`, `broken`}, source component count, generation config and seed. |
| End | `end_id`, `fragment_id`, `centre_um` (3 coordinates), `region_vertex_ids` (indices into the final fragment mesh), `label` from §2.4. |
| Break site | `site_id`, `fragment_id`, `centre_um`, `region_vertex_ids`, `type` ∈ {`end`, `side`}, `end_direction` (3-vector for `end`, null for `side`), and `partner`. In v1 the site refers to its labelled End record and always has `type = end`. |
| Partner | `fragment_id`, `attachment_point_um` (3 coordinates), `partner_type` ∈ {`end`, `side`}; v1 also requires `partner_site_id` and always has `partner_type = end`. |
| Synthetic cut | `cut_id`, the two `site_id`s; their partner references are reciprocal. Difficulty fields, computed by the generator from final fragment geometry: `gap_um` (realized surface-to-surface gap after capping), `local_radius_um` (neurite radius at the cut, from the gap-application step), `n_other_ends_within_r` (ends found by §2.5 on any other fragment of the neuron within `match_radius_um` of either site centre, including unlabeled ends; recomputed when `match_radius_um` changes). |

**Why difficulty fields:** every metric in §4.2 is also reported per stratum (gap, radius, candidate count). Without strata the benchmark yields one aggregate and cannot show which break classes a method fails on; the fields are free to compute at generation time and cost a record-format change if added later.

**OPEN — attachment convention:** `partner_attachment_rule` must specify the partner attachment point on the capped geometry (e.g. the partner centre), with checks against the recorded cut pair. **Why:** the attachment point determines the connecting direction, so it must be reproducible.

### 2.7 OPEN configuration and measurement plan

All entries below remain unset until approved; store chosen values and procedure versions in generation/evaluation config, rather than hard-coding them inside functions.

| Named parameter / procedure | What must be decided and measured |
| --- | --- |
| `delta_rule` (δ, µm) | Region extent and branch clearance. Measure local neurite radii and neighbouring-end/branch distances; compare region coverage and overlap. A multiple of local radius is a candidate, not a chosen rule. Specify how branching points and their distance to the full cut zone are measured, including the branch-clearance distance metric. |
| `end_finding_procedure`, `geodesic_procedure` | Select and version the shared geometry-only end detector, surface-centre rule and geodesic metric. Check synthetic-end coverage, duplicate detections and centre stability on representative fragments. |
| `end_direction_procedure` | Select binning, support length, vector normalization and sign convention; compare stability on bent, bulbous and thin ends using per-bin centroids. |
| `cut_fraction`, `seed`, `crossing_sampling_rule` | Set the fraction and seed; define the eligible-crossing denominator, rounding and handling of overlapping cuts, loop crossings and cuts that fail the two-end requirement. Measure eligible/accepted/rejected crossings and cut counts per neuron. |
| `gap_length_source`, `gap_application_rule` | Compare the 849992080 candidate-gap distribution (min / Q1 / median / Q3 / max = 0.02 / 0.23 / 0.85 / 2.4 / 4.9 µm) with port_z heal-edge mesh gaps (at-seam median 0.36 µm). Both are nearest-distance priors. Define how a sampled length removes material around the crossing; measure the realized surface-to-surface gap after capping. |
| `capping_method` | Compare candidate closed-dome caps with real ends using the survey's per-bin-centroid normalized radius profiles and end-shape categories; check closure and synthetic-vs-real shape differences. Select method and settings from these checks. |
| `volume_boundary_source`, `boundary_ignore_distance_um`, `boundary_label_precedence` | Obtain the volume boundary in the §1 frame, measure end-to-boundary distances and counts affected by the ignore zone, and decide synthetic-break/ignore precedence near it. A neuron's bounding box is not the volume boundary. |
| `two_cc_policy` | Review the four two-component pilot neurons as described in §2.2; record which ends and predictions a proposed policy would affect. |
| `partner_attachment_rule` | Fix the attachment convention in §2.6 and measure its offset from detected end centres and the realized gap. |
| `match_radius_um` (r), `region_distance_rule`, `matching_policy` | See §4.1. Measure same-fragment inter-end separation, region spacing and matching ambiguity; compare the proposed rule with alternatives before fixing it. |
| `prediction_extent_rule` | With R2/R3's arbitrary position sets, measure predicted-site spatial extent and region coverage. Decide whether/how to restrict a single prediction spanning several ends; minimum distance alone rewards an oversized set. |
| `ignore_prediction_rule`, `aggregation_rule`, `zero_denominator_rule` | Define association of predictions with ignored ends, micro/macro reporting, and treatment of neurons with zero accepted cuts or zero scored predictions. Report affected counts when comparing choices. |

## 3. Unified Algorithm I/O Interface

### 3.1 Method input

One invocation receives all fragments of one neuron as meshes in the native coordinate frame, plus opaque fragment ids for referencing them:

```text
fragments: [{fragment_id, vertices_um: float[N, 3], faces: int[M, 3]}]
```

The method derives any point cloud, skeleton or graph from these meshes. Source class, end labels, GT regions, cut records and partner mappings stay evaluator-only. **Why:** all methods must infer recovery from the same available geometry.

**Confirmed R1:** randomize fragment ids and input order, and shuffle each fragment's vertex and face order, reindexing faces and evaluator records consistently. Keep the randomization seed in config. **Why:** ids and storage order should not reveal which pieces came from a synthetic cut. Check mesh equivalence and GT references after shuffling.

### 3.2 Method output

**Confirmed R2:** all methods return this representation-independent logical schema:

```text
predicted_sites: [{predicted_site_id, fragment_id,
                   positions_um: float[P, 3], direction: optional float[3],
                   score: optional float}]
predicted_connections: [{site_a_id, site_b_id, score: optional float}]
```

Each site contains a nonempty set of finite positions (sampled points, skeleton nodes, or other geometric positions), with a valid input fragment id; each connection references two returned site ids. `score` is an optional confidence in [0, 1]; a missing score is treated as 1.0, so methods without calibrated confidence remain valid. **Why:** scores let the evaluator report precision–recall curves and threshold sensitivity in addition to the single operating point of §4.2; comparing representations at one uncalibrated threshold each is not informative. **Why:** the evaluator needs explicit sites and connections, and same-fragment matching requires fragment identity. Position-set extent remains **OPEN** (§2.7).

This schema specifies data interchange; representation, model and recovery-method design are separate tasks. Optional directions support diagnostics and an extension-line baseline, and do not affect site matching. **Why:** geometric direction estimates should not change which sites count as detected.

## 4. Evaluation

### 4.1 Objects and matching

**Count break sites once, independently of representation.** **Why:** element counts change with sampling density (100 points/µm² has ten times the elements of 10 points/µm²); element-level scores are per-representation diagnostics only.

A prediction can match a GT site only on the same fragment and within the GT region or a tolerance r of it. Matching is one-to-one: each prediction and each GT site is used at most once. **Why same-fragment:** 15 of 41 candidate gaps on 849992080 are below 0.3 µm, so opposite sides can be closer than r.

**OPEN — R3: a separate design review is required (2026-11-02).** Resolve the position-set hit rule, one-to-one assignment, region distance, prediction extent, duplicates and ties before implementing matching or reporting benchmark scores. The nearest-member rule and greedy assignment below are proposals for that review, not accepted rules.

For predicted position set P and GT region R, the proposal is:

```text
d(P, R) = min over p in P, q in R of ||p - q||₂
eligible(P, R) = same_fragment(P, R) and d(P, R) ≤ r
```

The proposed assignment sorts eligible pairs by increasing distance and greedily accepts a pair if both objects are still unmatched. The geometric realization of R for this distance (listed vertices or continuous surface region), tie handling, and r are **OPEN** (`region_distance_rule`, `matching_policy`, `match_radius_um`). **Why:** this makes the proposed position-set hit rule explicit. Measure ambiguity before choosing r; a value below the minimum separation of adjacent ends on one fragment is a candidate criterion.

Two review consequences remain **OPEN**: an arbitrarily large P can hit by containing just one near point (`prediction_extent_rule`); greedy matching can recover fewer sites than a maximum-cardinality assignment when eligible pairs overlap (`matching_policy`). Record both cases when comparing rules. Direction takes no part in matching.

### 4.2 Metrics

Counts: `n_gt_sites` = synthetic break sites (GT); `n_matched_sites` = GT sites matched one-to-one by a prediction; `n_pred_sites` = scored predicted sites; `n_gt_cuts` = accepted synthetic cuts; `n_recovered_cuts` = cuts recovered as defined below. The suffix `_intact` restricts a count to intact neurons. Per-neuron records retain the counts underlying every ratio. Aggregation and zero-denominator conventions are **OPEN** (§2.7).

| Metric | Definition and scope | Why |
| --- | --- | --- |
| Detection recall | `n_matched_sites / n_gt_sites`, on intact and broken neurons. | Synthetic cuts supply known positives in both groups. |
| Connection accuracy | `n_recovered_cuts / n_gt_cuts`, on both groups. A cut is recovered when both GT sites are matched and the matched predictions are linked to each other. A cut end linked to any other site, including a real break end, is wrong; adding the right link does not excuse a wrong link. | Recovery must select the correct partner, rather than merely detect both ends. |
| Detection precision | `n_matched_sites_intact / n_pred_sites_intact`, on intact neurons only (numerator and denominator from the same neurons); exclude predictions associated with `ignore` ends under the OPEN `ignore_prediction_rule`. Unmatched scored sites, including duplicate detections, are false positives. | Intact sources allow natural terminals to serve as known negatives; broken-source ends do not. |
| Neuron recovery fraction | **Confirmed R4:** report the fraction of neurons satisfying the source-class-specific conditions below. | Require all synthetic connections to be recovered, and reject extra edges where GT permits that judgment. |

**Neuron-level success conditions (confirmed 2026-11-02):** these apply to the predicted connections returned in §3.2; correspondence to a GT edge uses the matching rule to be settled in R3.

- **Intact neuron:** every synthetic cut has its corresponding correct GT edge, there are no wrong edges, and there are no other edges. Thus every returned connection must correspond to a synthetic-cut GT edge. The `ignore` exclusion for detection precision does not permit extra connections in this neuron-level criterion.
- **Broken neuron:** every synthetic cut has its corresponding correct GT edge, and there are no wrong edges involving a synthetic break site. Other edges do not affect neuron-level success; predictions joining unlabeled source ends remain unscored (§4.3).

**Why:** intact sources permit checking the entire returned connection set. Broken sources provide GT only for synthetic cuts, so connections outside those cuts cannot be judged. Zero-cut neurons and duplicate edge correspondence remain **OPEN** (`zero_denominator_rule` and R3).

### 4.3 Unscored predictions and diagnostics

On broken neurons, a predicted site unmatched to any synthetic break site is `unscored`; a predicted connection is `unscored` if neither endpoint matches a synthetic break site. A connection touching a matched synthetic site and the wrong partner is scored as wrong (§4.2). **Why:** GT exists only for synthetic cuts; a real break end may be a valid prediction, and linking a synthetic end incorrectly must still count as an error.

Count and report unscored predicted sites and connections separately on broken neurons. **Why:** this shows how many predictions fall outside synthetic GT, including possible real breaks, without asserting that those predictions are correct.

Report every §4.2 metric per difficulty stratum of the synthetic-cut fields in §2.6 (`gap_um`, `local_radius_um`, `n_other_ends_within_r`); bin edges are set from the pilot's measured distributions and stored in evaluation config. When scores are returned (§3.2), also report detection and connection precision–recall curves across score thresholds.

Report per-neuron metrics, outliers and failure cases alongside aggregates, including generation/end-finding failures, zero-cut neurons, matching ambiguities and duplicate detections. Keep element-level and direction diagnostics separate from the object metrics. **Why:** aggregate scores can hide systematic failures and representation-dependent behavior.

Bridge-geometry scoring and side-type cuts are outside the current evaluation contract; side cuts await v2 and the side-break survey. **Why:** the current GT and connection metrics cover v1 end-to-end cuts.
