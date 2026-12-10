> **Archived pilot, November 2026.** This document records the original Hemibrain proposal. See the [current project](../../README.md) for the implemented experiments.

# Pilot plan: Implement the data contract and evaluate the 100-neuron pilot

**Done when:** the approved contract is implemented end to end on the fixed 100-neuron pilot: generator → evaluator-only GT records → evaluation script, with reproducible configs, generation checks, per-neuron metrics, outliers and failure cases. R3 matching and the OPEN choices needed by that implementation must be resolved before benchmark scores are reported.
**Updated:** 2026-11-03

## Steps

- [x] Establish `docs/pilot/DATA_CONTRACT.md` and `GLOSSARY.md`; R1, R2 and the class-specific R4 conditions confirmed on 2026-11-02. R3 remains OPEN.
- [ ] Hold a separate design review for R3 (contract §4.1): position-set hit rule, one-to-one matching, region distance, oversized predictions, duplicate predictions/edges and ties. Record the outcome as a proposed contract diff.
- [ ] Resolve the generation and evaluation choices needed for the pilot using contract §2.7's measurement plan; put parameters, seeds and procedure versions in config.
- [ ] Implement the generator and GT records under contract §2. Before a batch, check shapes, µm coordinate frame, cap closure/shape, realized gaps, shared end-finding coverage, GT references and runtime on 1–3 representative neurons. Report failures rather than silently dropping them.
- [ ] Implement the unified method I/O and evaluator under contract §3/§4 after the required OPEN rules are settled. Verify object counts, same-fragment matching, wrong/extra-edge behavior, ignore exclusions and broken-neuron unscored predictions.
- [ ] Run generator → GT records → evaluation on `data/pilot_ids100.txt`; report aggregates with per-neuron outliers and failure cases. Record the run in the experiment log. Store derived files under `runs/<YYYY-MM-DD>_<name>/`.
- [ ] **Separate side-break/junction survey:** review the end-to-side and side-to-side candidates (849992080: 14 end-to-side and 3 side-to-side among 41 candidate gaps; more from the 2026-10-26 `port_z` survey). Batch-render and review the PNGs, including the unreviewed break-type candidates. Test this hypothesis: an end-to-end break is judged by extending the end; if the extension line meets a fragment consistently with the neuron's geometry and connectivity, that fragment is the partner. If the line meets no fragment and the partner is far away or parallel, the case looks like a broken junction. Treat this as a hypothesis to examine, not GT; the result decides v2 side cuts.
- [ ] **Separate v2 location work:** cover the 57 % of measured ports off the slab seams (2026-10-26 `port_z` survey), including the resulting check against the v1 x-plane shortcut. These heal-derived measurements are priors only. Keep this separate from v1 and from the side-cut decision.

## Decided

- `docs/pilot/DATA_CONTRACT.md` is the source of truth for data, GT, method I/O and evaluation; changes to settled sections are proposed as a diff and reviewed. `GLOSSARY.md` defines the terms. The pilot includes intact and broken source neurons, distinguished by one versus multiple connected components after exact weld.
- R1 input randomization, R2 output schema and R4 neuron success are confirmed. The exact intact/broken edge conditions live in contract §4.2; R3 requires another design review.
- Earlier break surveys and representation probes (GAE, MorphVAE) are complete; their results inform the contract's priors but are not part of the benchmark.

## Open / blocked

- R3 matching: separate design review required before implementing matching or reporting benchmark scores.
- Generator/evaluator choices: contract §2.7 names each OPEN parameter and its measurement plan, including δ, r, cut fraction, gap source, capping, end/direction procedures, boundary ignore rules, aggregation and zero-cut handling.
- **Separate two-component-neuron handling:** four pilot neurons have two source components; a detached soma is a hypothesis (contract §2.2). Label handling (`two_cc_policy`) is deferred to implementation and requires review of those cases; no soma label or source connection may be inferred from heal_skeleton.
- The full PNG classification review of break-type candidates has not been performed. The side/junction survey remains evidence for v2, outside v1 GT.

## Not now

- Method design, representation choices and recovery-method experiments: defer to a separate later task. They are not benchmark requirements.
- Bridge-geometry scoring and side-type cuts; the latter await the side-break survey and a v2 contract diff.
- The 25,896-mesh census and full-scale benchmark expansion: neither has run; the current implementation target is the fixed 100-neuron pilot.

---
On completion: move lasting content into DATA_CONTRACT, GLOSSARY and the decision/experiment records, add an `**Outcome:**` line at the top, archive this file under a dated name, and start a fresh one from the same sections.
