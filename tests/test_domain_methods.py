"""Spatial domain methods, deterministic defaults, and resolution modes."""

import builtins
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from numpy.testing import assert_array_equal, assert_allclose
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score

import wand.train.evidence as evidence
from wand.data.geometry import deterministic_knn_indices
from wand.train.evidence import build_multi_k_domains


class DomainMethodsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1729)
        self.points = np.column_stack((np.arange(24) % 6, np.arange(24) // 6)).astype(float)
        self.counts = rng.poisson(3.0, size=(24, 9))
        self.counts[:12, :3] += 7
        self.options = dict(ring_ks=(2, 4, 8, 12), max_domain_genes=7, random_state=23)

    def test_default_matches_frozen_labels(self):
        expected = {
            1: [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            2: [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            3: [1, 2, 2, 0, 0, 0, 1, 1, 2, 2, 0, 0, 2, 1, 1, 2, 1, 2, 1, 1, 2, 2, 1, 2],
            4: [2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 3, 3, 2, 1, 2, 2, 2, 2, 1, 1, 2, 0, 2, 2],
            18: [1, 1, 4, 3, 4, 3, 0, 1, 1, 4, 3, 3, 1, 2, 0, 1, 5, 1, 2, 0, 1, 5, 5, 0],
        }
        result = build_multi_k_domains(self.counts, self.points, k_values=tuple(expected), **self.options)
        for k, labels in expected.items():
            assert_array_equal(result[k], labels)

    def test_kmeans_and_ward_single_multi_sparse_dense_determinism(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward"):
            with self.subTest(method=method):
                multiple = build_multi_k_domains(
                    sparse.csr_matrix(self.counts), self.points, method=method,
                    k_values=(2, 3, 4, 18), **self.options,
                )
                single = build_multi_k_domains(self.counts, self.points, method=method, k_values=3, **self.options)
                repeated = build_multi_k_domains(
                    self.counts, self.points, method=method, k_values=(2, 3, 4, 18), **self.options,
                )
                self.assertEqual(list(multiple), [2, 3, 4, 18])
                for k, labels in multiple.items():
                    self.assertEqual(labels.dtype, np.int64)
                    self.assertEqual(np.unique(labels).size, min(k, 6))
                    assert_array_equal(labels, repeated[k])
                assert_array_equal(single[3], multiple[3])

    def test_equivalent_effective_k_reuses_fit_and_returns_independent_arrays(self):
        for method in ("multiscale_kmeans", "banksy_kmeans"):
            with self.subTest(method=method), patch.object(evidence, "KMeans", wraps=KMeans) as fitting:
                labels = build_multi_k_domains(
                    self.counts, self.points, method=method, k_values=(1, 2, 6, 100), **self.options,
                )
                self.assertEqual(fitting.call_count, 2)
                assert_array_equal(labels[1], labels[2])
                assert_array_equal(labels[6], labels[100])
                self.assertFalse(np.shares_memory(labels[1], labels[2]))

    def test_ward_fits_one_full_hierarchy_and_cuts_nested_partitions(self):
        with patch.object(evidence, "AgglomerativeClustering", wraps=AgglomerativeClustering) as fitting:
            labels = build_multi_k_domains(
                self.counts, self.points, method="spatial_ward", k_values=(2, 3, 4, 18), **self.options,
            )
        self.assertEqual(fitting.call_count, 1)
        self.assertEqual(fitting.call_args.kwargs["n_clusters"], 2)
        self.assertEqual(fitting.call_args.kwargs["linkage"], "ward")
        self.assertTrue(fitting.call_args.kwargs["compute_full_tree"])
        graph = fitting.call_args.kwargs["connectivity"]
        self.assertTrue(sparse.isspmatrix_csr(graph))
        self.assertEqual((graph != graph.T).nnz, 0)
        for low, high in ((2, 3), (3, 4), (4, 18)):
            for group in np.unique(labels[high]):
                self.assertEqual(np.unique(labels[low][labels[high] == group]).size, 1)

    def test_tree_cut_agrees_with_public_agglomerative_result(self):
        model = AgglomerativeClustering(n_clusters=4, compute_full_tree=True).fit(self.counts)
        actual = evidence._cut_domain_tree(model.children_, len(self.points), 4)
        self.assertEqual(adjusted_rand_score(model.labels_, actual), 1.0)
        assert_array_equal(evidence._cut_domain_tree(model.children_, len(self.points), 24), np.arange(24))
        assert_array_equal(evidence._cut_domain_tree(model.children_, len(self.points), 1), np.zeros(24))

    def test_ward_suppresses_only_disconnected_component_warning(self):
        class WarningModel:
            def __init__(self, **kwargs):
                pass

            def fit(self, features):
                warnings.warn("the number of connected components is 2", UserWarning)
                warnings.warn("unrelated clustering warning", UserWarning)
                fitted = AgglomerativeClustering(n_clusters=2, compute_full_tree=True).fit(features)
                self.children_ = fitted.children_
                return self

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch.object(evidence, "AgglomerativeClustering", WarningModel):
                build_multi_k_domains(self.counts, self.points, method="spatial_ward", k_values=2, **self.options)
        self.assertEqual([str(item.message) for item in caught], ["unrelated clustering warning"])

    def test_banksy_weighted_mean_and_azimuthal_gradient(self):
        points = self.points[:8]
        expression = np.log1p(self.counts[:8, :3].astype(float))
        neighbors = deterministic_knn_indices(points, 4)
        offsets = points[neighbors] - points[:, None, :]
        distances = np.linalg.norm(offsets, axis=2)
        weights = np.stack([
            np.exp(-0.5 * (row / np.median(row[row > 0])) ** 2) for row in distances
        ])
        weights /= weights.sum(axis=1, keepdims=True)
        standardized = evidence._standardize(expression)
        neighbor_expression = standardized[neighbors]
        mean = evidence._standardize(np.sum(weights[:, :, None] * neighbor_expression, axis=1))
        angles = np.arctan2(offsets[:, :, 1], offsets[:, :, 0])
        cosine = np.sum((weights * np.cos(angles))[:, :, None] * neighbor_expression, axis=1)
        sine = np.sum((weights * np.sin(angles))[:, :, None] * neighbor_expression, axis=1)
        gradient = evidence._standardize(np.hypot(cosine, sine))
        expected = np.concatenate([np.sqrt(0.2) * standardized, np.sqrt(0.4) * mean, np.sqrt(0.4) * gradient], axis=1)
        with patch.object(evidence, "TruncatedSVD") as reduction:
            reduction.return_value.fit_transform.side_effect = lambda values: values
            actual = evidence._banksy_domain_features(
                sparse.csr_matrix(expression), np.arange(3), points, (2, 4, 6, 7), 0.8, 23,
            )
        self.assertEqual(reduction.call_args.kwargs["n_components"], 7)
        assert_allclose(actual, evidence._standardize(expected), atol=1.0e-12)

    def test_banksy_one_dimensional_coordinates_and_lambda_endpoints(self):
        for lam in (0.0, 0.8, 1.0):
            with self.subTest(lam=lam):
                labels = build_multi_k_domains(
                    self.counts, self.points[:, :1], method="banksy_kmeans",
                    banksy_lambda=lam, k_values=3, **self.options,
                )
                self.assertEqual(np.unique(labels[3]).size, 3)

    def test_empty_expression_and_duplicate_coordinates_have_spatial_fallback(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward"):
            for points in (self.points, np.zeros_like(self.points)):
                with self.subTest(method=method, duplicate_coordinates=not points.any()):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        warnings.simplefilter("ignore", UserWarning)
                        result = build_multi_k_domains(
                            np.zeros((len(points), 2)), points, method=method, k_values=3, **self.options,
                        )
                    self.assertGreaterEqual(np.unique(result[3]).size, 2)

    def test_all_methods_empty_singleton_and_small_slide_clamping(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"):
            for n_spots in (0, 1):
                with self.subTest(method=method, n_spots=n_spots):
                    labels = build_multi_k_domains(
                        self.counts[:n_spots], self.points[:n_spots], method=method, k_values=(2, 18), **self.options,
                    )
                    self.assertEqual(list(labels), [2, 18])
                    for values in labels.values():
                        assert_array_equal(values, np.zeros(n_spots, dtype=np.int64))
            if method != "spatial_leiden":
                for n_spots in (2, 3, 4):
                    labels = build_multi_k_domains(
                        self.counts[:n_spots, :1], self.points[:n_spots], method=method, k_values=18, **self.options,
                    )
                    count = np.unique(labels[18]).size
                    self.assertGreaterEqual(count, 1)
                    self.assertLessEqual(count, 2)
                    if n_spots >= 4:
                        self.assertEqual(count, 2)

    def test_resolution_mode_empty_singleton_keeps_every_entry(self):
        for n_spots in (0, 1):
            labels = build_multi_k_domains(
                self.counts[:n_spots], self.points[:n_spots], k_values=(),
                method="spatial_leiden", resolutions=(0.2, 0.2, 0.8),
            )
            self.assertEqual(list(labels), [1, 2, 3])
            for values in labels.values():
                assert_array_equal(values, np.zeros(n_spots, dtype=np.int64))

    def test_invalid_method_lambda_and_k_values(self):
        for method in ("unknown", "leiden", ""):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "domain method"):
                build_multi_k_domains(self.counts, self.points, method=method)
        for lam in (-0.1, 1.1, np.nan, np.inf, -np.inf, "invalid", None):
            with self.subTest(lam=lam), self.assertRaisesRegex(ValueError, "banksy_lambda"):
                build_multi_k_domains(self.counts, self.points, banksy_lambda=lam)
        for ks in ((), 0, -1, True, False, [True], [0], [2, -1], 2.5, [2.5], "2"):
            with self.subTest(ks=ks), self.assertRaisesRegex(ValueError, "k_values"):
                build_multi_k_domains(self.counts, self.points, k_values=ks)

    def test_invalid_resolutions_and_method_conflict(self):
        for resolution in (0.0, -1.0, (), [0.2, np.nan], np.inf, True, [True], "0.5"):
            with self.subTest(resolution=resolution), self.assertRaisesRegex(ValueError, "resolutions"):
                build_multi_k_domains(self.counts, self.points, method="spatial_leiden", resolutions=resolution)
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward"):
            with self.subTest(method=method), self.assertRaisesRegex(
                ValueError, "resolutions is only supported when method='spatial_leiden'",
            ):
                build_multi_k_domains(self.counts, self.points, method=method, resolutions=0.5)

    def test_existing_input_validation_applies_to_new_methods(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"):
            with self.subTest(method=method):
                with self.assertRaisesRegex(ValueError, "same number of spots"):
                    build_multi_k_domains(self.counts[:-1], self.points, method=method)
                for bad_counts in (np.full_like(self.counts, -1), np.full(self.counts.shape, np.inf)):
                    with self.assertRaisesRegex(ValueError, "finite and nonnegative"):
                        build_multi_k_domains(bad_counts, self.points, method=method)
                with self.assertRaisesRegex(ValueError, "ring_ks"):
                    build_multi_k_domains(self.counts, self.points, method=method, ring_ks=(2, 4))
                with self.assertRaisesRegex(ValueError, "max_domain_genes"):
                    build_multi_k_domains(self.counts, self.points, method=method, max_domain_genes=0)

    def test_leiden_optional_dependencies_have_actionable_error(self):
        original_import = builtins.__import__

        def import_without_optional(name, *args, **kwargs):
            if name in ("igraph", "leidenalg"):
                raise ImportError(name)
            return original_import(name, *args, **kwargs)

        expected = (
            "domain_method='spatial_leiden' requires optional clustering dependencies "
            "(`python-igraph` and `leidenalg`). Install them with "
            "`pip install 'wand-spatial[clustering]'` or `pip install python-igraph leidenalg`."
        )
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward"):
            with patch("builtins.__import__", side_effect=import_without_optional):
                build_multi_k_domains(self.counts, self.points, method=method, k_values=2, **self.options)
        with patch("builtins.__import__", side_effect=import_without_optional):
            with self.assertRaises(ImportError) as raised:
                build_multi_k_domains(self.counts, self.points, method="spatial_leiden", k_values=2, **self.options)
        self.assertEqual(str(raised.exception), expected)

    @unittest.skipUnless(
        importlib.util.find_spec("igraph") is not None and importlib.util.find_spec("leidenalg") is not None,
        "optional Leiden dependencies are not installed",
    )
    def test_leiden_real_single_multi_k_and_resolution_without_scanpy(self):
        original_import = builtins.__import__

        def import_without_scanpy(name, *args, **kwargs):
            if name == "scanpy" or name.startswith("scanpy."):
                raise ImportError("scanpy disabled for test")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=import_without_scanpy):
            single = build_multi_k_domains(self.counts, self.points, method="spatial_leiden", k_values=3, **self.options)
            multiple = build_multi_k_domains(
                self.counts, self.points, method="spatial_leiden", k_values=(2, 3, 4, 18), **self.options,
            )
            scalar_resolution = build_multi_k_domains(
                self.counts, self.points, method="spatial_leiden", k_values=(), resolutions=0.6, **self.options,
            )
            multi_resolution = build_multi_k_domains(
                self.counts, self.points, method="spatial_leiden", k_values=(), resolutions=(0.3, 0.6, 1.0), **self.options,
            )
        self.assertEqual(list(multiple), [2, 3, 4, 18])
        assert_array_equal(single[3], multiple[3])
        self.assertEqual(len(scalar_resolution), 1)
        self.assertEqual(len(multi_resolution), 3)
        for labels in multiple.values():
            self.assertEqual(labels.shape, (24,))
            self.assertGreaterEqual(np.unique(labels).size, 2)
        assert_array_equal(next(iter(scalar_resolution.values())), list(multi_resolution.values())[1])


class MockLeidenTests(unittest.TestCase):
    def _run(self, memberships, *, ks=(2, 3), resolutions=None, n_spots=24):
        calls = []
        graph_holder = []

        class Graph:
            def __init__(self, n, edges, directed):
                self.n = n
                self.edges = edges
                self.directed = directed
                self.es = {}
                graph_holder.append(self)

        def find_partition(graph, partition_type, *, weights, resolution_parameter, seed):
            calls.append((resolution_parameter, weights, seed))
            count = memberships(resolution_parameter)
            return SimpleNamespace(membership=np.arange(n_spots) % count)

        fake_igraph = SimpleNamespace(Graph=Graph)
        fake_leiden = SimpleNamespace(find_partition=find_partition, RBConfigurationVertexPartition=object())
        points = np.column_stack((np.arange(n_spots), np.zeros(n_spots)))
        features = points.astype(float)
        with patch.dict(sys.modules, {"igraph": fake_igraph, "leidenalg": fake_leiden}):
            result = evidence._leiden_domain_partitions(features, points, ks, resolutions, 29)
        return result, calls, graph_holder[0]

    def test_resolution_collisions_keep_all_partitions_and_cache_repeated_resolution(self):
        result, calls, graph = self._run(lambda resolution: 2, resolutions=(0.3, 0.6, 0.3))
        self.assertEqual(list(result), [2, 3, 4])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(weight == "weight" and seed == 29 for _, weight, seed in calls))
        self.assertFalse(graph.directed)
        self.assertEqual(graph.n, 24)
        self.assertTrue(all(left < right for left, right in graph.edges))
        self.assertEqual(len(graph.edges), len(graph.es["weight"]))
        self.assertTrue(all(0 < weight <= 1 for weight in graph.es["weight"]))

    def test_target_k_search_uses_bisection_and_cached_resolutions(self):
        threshold = float(np.geomspace(0.05, 3.0, 14)[6])

        def memberships(resolution):
            if resolution < threshold + 0.005:
                return 2
            if resolution < threshold + 0.015:
                return 3
            return 4

        result, calls, _ = self._run(memberships, ks=(2, 3, 4))
        self.assertEqual(np.unique(result[3]).size, 3)
        self.assertGreater(len(calls), 14)
        self.assertLessEqual(len(calls), 20)
        self.assertEqual(len(calls), len({resolution for resolution, _, _ in calls}))

    def test_target_k_prefers_nontrivial_closest_and_falls_back_spatially(self):
        result, _, _ = self._run(lambda resolution: 1 if resolution < 1 else 4, ks=(2,))
        self.assertGreaterEqual(np.unique(result[2]).size, 2)
        fallback, calls, _ = self._run(lambda resolution: 1, ks=(2, 3))
        self.assertEqual(len(calls), 14)
        self.assertEqual(np.unique(fallback[2]).size, 2)
        self.assertEqual(np.unique(fallback[3]).size, 3)


if __name__ == "__main__":
    unittest.main()
