# What counts as a correct bridge?

A **fragment** is a connected component of the input skeleton. A candidate is an unordered pair of nodes in different components. Coordinates, radii and all distances use micrometers. A negative parent row denotes a root. The SWC reader accepts arbitrary nonnegative node IDs, converts them to zero-based rows, and rejects missing parents and cycles.

The distance baseline minimizes node distance for each pair of components. Kruskal's algorithm selects bridges between components. The optional direction penalty adds a cost for tips that point away from a proposed bridge. The default search includes internal nodes. Restricting the search to tips can leave a component disconnected.

## Known cuts

The sampler in `fracture.py` can remove cable around a point, trim a side arm or cut several branches near a plane. It preserves the source row of every surviving node. A predictor receives only the remaining skeleton. The scorer also receives the removed nodes and the reference paths.

A two-ended cut counts as a **partner hit** if the predicted tree directly joins its two fragments. At a junction the predicted links between the affected fragments must connect all of them. A **site hit** additionally requires that every selected endpoint lies within the inclusive tolerance along its own surviving skeleton. An attachment across a tight bend may be close in space but far away along the branch. Edges between originally separate components have no synthetic label.

Run `python -m pytest -q tests/test_fracture.py tests/test_metrics.py` to check a seeded cut, a wrong attachment, a skipped middle piece, a three-arm junction and a cyclic prediction. The four rows in `data/example_gaps.csv` are illustrative inputs for the seeded test. The original empirical gap distribution is not included.
