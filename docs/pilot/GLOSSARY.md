> **Archived pilot, November 2026.** This document records the original Hemibrain proposal. See the [current project](../../README.md) for the implemented experiments.

# Neurite Fragment Recovery

Recovering connections between fragments of one hemibrain neuron, benchmarked on synthetic fractures of intact and broken neurons.

## Language

**intact neuron**:
A neuron whose source mesh has exactly one connected component. This describes mesh connectivity, independently of truncation at the hemibrain volume boundary.
_Avoid_: complete neuron, single-piece neuron

**broken neuron**:
A neuron whose source mesh has two or more connected components, representing real breaks in the source data.
_Avoid_: broke neuron, fragmented neuron

**fragment**:
One piece after synthetic cutting, serving as a method's input unit. An uncut source component of a broken neuron is also a fragment.
_Avoid_: patch, source component (when referring to the post-cut input unit)

**end**:
A place where a fragment terminates. The term carries no label by itself.
_Avoid_: break site (unless the end is known to be a break)

**natural terminal**:
An end that is a true terminal of the neuron.
_Avoid_: negative end

**break site**:
A location where a fragment was broken, which may be at an end or on a side. Synthetic break sites have ground truth from our own cuts.
_Avoid_: port, endpoint (when the intended meaning is a break site)

**synthetic cut**:
A break we make in a source neuron to create ground truth. It yields break sites whose partners are known.
_Avoid_: fracture (when the intended meaning is our own cut), real break

**partner**:
The location on a fragment to which a break site should connect.
_Avoid_: nearest fragment, nearest end

**ignore**:
The label for an end excluded from scoring; on intact neurons it applies to ends near the volume boundary.
_Avoid_: unlabeled, unscored

**unlabeled**:
The label for an end on a broken neuron that is not a synthetic break site. It may be a natural terminal or a real break.
_Avoid_: negative, ignore

**unscored**:
A prediction on a broken neuron that does not involve a synthetic break site.
_Avoid_: incorrect, unlabeled, ignore
