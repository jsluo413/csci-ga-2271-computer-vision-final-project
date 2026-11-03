# neuromend

Recovering connections between fragments of one hemibrain neuron. The benchmark uses synthetic cuts on intact and broken neurons: an intact neuron's source mesh has one connected component, and a broken neuron's has several.

Data: [hemibrain](https://www.janelia.org/project-team/flyem/hemibrain) cleaned neuron meshes (OBJ, µm).

## Contents

- `GLOSSARY.md`: project terminology (fragment, end, break site, partner, …). Use these terms in code and reports.
- `docs/DATA_CONTRACT.md`: data sources, synthetic cut rules, ground truth, method I/O and evaluation metrics. Sections marked **OPEN** are not settled yet.
- `docs/CURRENT_TASK.md`: current goal, steps and open questions.
- `data/pilot_ids100.txt`: the 100 hemibrain body ids of the pilot set.
