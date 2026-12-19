"""Review exported skeleton links against a partial history of segmentation edits."""

import networkx as nx

from .flywire_swc_tips import tree_path


def replay(events):
    """Map surviving undirected edges to their last addition in chronological order.

    Each event is (operation_id, details). Replay in the original segmentation
    graph, before mapping active endpoints to mesh pieces.
    """
    active = {}
    for op, detail in events:
        for edge in detail.get("removed_edges") or []:
            active.pop(tuple(sorted(edge)), None)
        for edge in detail.get("added_edges") or []:
            active[tuple(sorted(edge))] = op
    return active


def review_path(forest, sample_ids, crossing):
    """Return xyz along the SWC path after checking the saved row-to-ID mapping."""
    a, b = crossing.node_a, crossing.node_b
    if (sample_ids[a], sample_ids[b]) != (crossing.id_a, crossing.id_b):
        raise ValueError("SWC ID mismatch")
    path = tree_path(forest.parent, a, b)
    if path is None or (len(path) == 2) != (crossing.gap_nodes == 0):
        raise ValueError("SWC path mismatch")
    return forest.xyz[path]


def candidate_swaps(rows, edit_pairs):
    """Yield each missing edit pair and the SWC crossings it could replace.

    Work on one neuron's piece multigraph. A crossing is eligible if removing
    just that edge separates the two edit endpoints. Keep supported pairs.
    """
    graph = nx.MultiGraph()
    for r in rows:
        graph.add_edge(r.piece_a, r.piece_b, key=r.number)
    pairs = {tuple(sorted(p)) for p in edit_pairs if p[0] != p[1]}
    confirmed = {p for p in pairs if graph.has_edge(*p)}
    for a, b in sorted(pairs - confirmed):
        if a not in graph or b not in graph or not nx.has_path(graph, a, b):
            continue
        path = nx.shortest_path(graph, a, b)
        eligible = []
        for u, v in zip(path, path[1:]):
            if tuple(sorted((u, v))) in confirmed:
                continue
            for number in graph[u][v]:
                cut = graph.copy()
                cut.remove_edge(u, v, number)
                if not nx.has_path(cut, a, b):
                    eligible.append(number)
        if eligible:
            yield (a, b), eligible
