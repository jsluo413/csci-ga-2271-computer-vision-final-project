import unittest
from io import BytesIO

import numpy as np
from scipy.sparse.csgraph import connected_components

from neuromend.oracle_writeback import Mesh, Skeleton, map_caps, mesh_graph, vote, writeback
from neuromend.synthetic_corruption import cut, planes, reference_caps, tube, tube_skeleton

PATH = [[0, 0, -2], [0, 0, 2]]
DOUBLE = (0.08, 0.12, 0.08)
METHODS = ("nearest", "vertex", "geodesic")


def volume(mesh):
    a, b, c = mesh.vertices[mesh.faces.T]
    return np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6


class TestSlabGeometry(unittest.TestCase):
    def test_empty_widths_leave_observation_unchanged(self):
        original = tube()
        observed = cut(original, planes(0, []))
        np.testing.assert_array_equal(observed.vertices, original.vertices)
        np.testing.assert_array_equal(observed.faces, original.faces)

    def test_cuts_preserve_expected_volume_and_component_count(self):
        original = tube()
        for widths, pieces in [([0.12], 2), (DOUBLE, 3)]:
            with self.subTest(widths=widths):
                bounds = planes(0, widths)
                observed = cut(original, bounds)
                _, labels = connected_components(mesh_graph(observed), directed=False)
                self.assertEqual(len(np.unique(labels)), pieces)
                removed_um = sum(widths[::2])
                self.assertAlmostEqual(volume(observed) / volume(original), 1 - removed_um / 4)
                z = observed.vertices[:, 2]
                for low, high in bounds.reshape(-1, 2):
                    self.assertFalse(np.any((z > low) & (z < high)))

    def test_observations_exclude_cap_ids_and_reference_paths(self):
        archive = BytesIO()
        cut(tube(), planes(0, DOUBLE)).save(archive)
        archive.seek(0)
        with np.load(archive, allow_pickle=False) as saved:
            self.assertEqual(set(saved.files), {"V", "F"})
            skeleton = tube_skeleton(Mesh(saved["V"], saved["F"]), 1)
        self.assertGreater(len(skeleton.nodes), 0)

    def test_missing_or_ambiguous_reference_stays_unresolved(self):
        bounds = planes(0, [0.12])
        mesh = cut(tube(), bounds)
        for path in ([[1, 0, -2], [1, 0, 2]], PATH + [[0, 0, -2]], PATH[:1]):
            with self.subTest(path=path), self.assertRaises(ValueError):
                reference_caps(mesh, path, bounds)

    def test_reject_invalid_input(self):
        for widths in ([0], [-0.1], [1, 2], [1, np.nan, 1]):
            with self.subTest(widths=widths), self.assertRaises(ValueError):
                planes(0, widths)
        source = tube()
        with self.assertRaises(ValueError):
            cut(Mesh(source.vertices, source.faces[:-1]), planes(0, [0.12]))
        for bounds in ([-0.1, -0.2], [-0.4, 0.4], [3.0, 4.0]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                cut(source, bounds)


class TestWriteback(unittest.TestCase):
    def test_middle_without_nodes_is_never_bypassed(self):
        bounds = planes(0, DOUBLE)
        observed = cut(tube(), bounds)
        caps, pairs = reference_caps(observed, PATH, bounds)
        skeleton = tube_skeleton(observed, 50)
        mappings = map_caps(observed, caps, skeleton)
        self.assertEqual(mappings[1].piece, mappings[2].piece)
        for method in METHODS:
            bridges = writeback(skeleton, mappings, pairs, method)
            self.assertEqual([r.status for r in bridges], ["unmapped", "unmapped"])
            self.assertEqual((bridges[0].b, bridges[1].a), (-1, -1))

    def test_recovered_middle_connects_both_sides_once(self):
        bounds = planes(0, DOUBLE)
        observed = cut(tube(), bounds)
        skeleton = tube_skeleton(observed, 1)
        caps, pairs = reference_caps(observed, PATH, bounds)
        mappings = map_caps(observed, caps, skeleton)
        for method in METHODS:
            bridges = writeback(skeleton, mappings, pairs + [pairs[0]], method)
            self.assertEqual([r.status for r in bridges], ["written", "written", "cycle"])
            endpoints = [node for r in bridges[:2] for node in (r.a, r.b)]
            np.testing.assert_allclose(skeleton.nodes[endpoints, 2], bounds)
            self.assertIn((bridges[0].b, bridges[1].a), list(map(tuple, skeleton.edges)))

    def test_nearest_is_restricted_to_the_cap_piece(self):
        bounds = planes(0, [0.12])
        observed = cut(tube(), bounds)
        labels = connected_components(mesh_graph(observed), directed=False)[1]
        nodes = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.07]])
        skeleton = Skeleton(nodes, np.empty((0, 2), dtype=int), labels)
        caps, pairs = reference_caps(observed, PATH, bounds)
        mappings = map_caps(observed, caps, skeleton)
        self.assertEqual([m.nearest for m in mappings], [0, 1])
        self.assertEqual(writeback(skeleton, mappings, pairs)[0].status, "written")
        invalid = Skeleton(nodes, np.array([[0, 1]]), labels)
        with self.assertRaisesRegex(ValueError, "different mesh pieces"):
            map_caps(observed, caps, invalid)

    def test_geodesic_vote_uses_neighbors_when_cap_vertices_are_unmapped(self):
        bounds = planes(0, [0.12])
        observed = cut(tube(), bounds)
        caps, _ = reference_caps(observed, PATH, bounds)
        skeleton = tube_skeleton(observed, 1)
        mapping = skeleton.vertex_node.copy()
        mapping[np.unique(caps[0])] = -1
        partial = Skeleton(skeleton.nodes, skeleton.edges, mapping)
        first = map_caps(observed, caps, partial)[0]
        self.assertEqual(first.vertex, -1)
        self.assertGreaterEqual(first.geodesic, 0)
        self.assertLess(skeleton.nodes[first.geodesic, 2], 0)
        short = map_caps(observed, caps, partial, radius_um=0.1)[0]
        self.assertEqual(short.geodesic, -1)

    def test_weights_ignore_missing_nodes(self):
        self.assertEqual(vote(np.array([-1, -1]), np.ones(2)), -1)
        self.assertEqual(vote(np.array([-1, 3, 4, 4]), np.array([8.0, 1.0, 0.6, 0.6])), 4)
