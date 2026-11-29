import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from wand.constants import CONTEXT_ROLE_CONTRAST, CONTEXT_ROLE_CORRELATION
from wand.data import (
    GeneIdentityStore,
    build_niche_cache,
    coordinates,
    deterministic_knn_indices,
    gene_names,
    rank_context_genes,
    ring_indices,
    select_context_genes,
)
from wand.data.selector import _select_candidate_columns


class DataTests(unittest.TestCase):
    def setUp(self):
        self.counts = np.asarray(
            [[2, 0, 3, 0], [0, 4, 0, 1], [1, 2, 0, 0], [0, 0, 2, 5], [4, 0, 0, 2]],
            dtype=np.float32,
        )
        self.genes = ["A", "B", "C", "D"]
        self.coords = np.asarray([[0, 0], [1, 0], [0, 1], [2, 1], [1, 3]], dtype=np.float32)
        self.identity = GeneIdentityStore.canonical_index(self.genes)

    def build(self, **kwargs):
        return build_niche_cache(
            self.counts,
            self.genes,
            self.coords,
            context_gene_count=3,
            gene_identity_store=self.identity,
            **kwargs,
        )

    def test_target_exclusion_and_dual_roles(self):
        cache = self.build()
        batch = cache.batch_sample(
            [0, 1], "A", context_genes=["A", "B", "C"], context_roles=[1, 1, 2]
        )
        self.assertEqual(
            set(batch),
            {"context_features", "context_gene_ids", "context_role_ids", "context_mask", "target_gene_id"},
        )
        self.assertFalse(np.any(batch["context_gene_ids"] == self.identity.encode("A")))
        np.testing.assert_array_equal(batch["context_role_ids"][0], [1, 2, 0])
        np.testing.assert_array_equal(batch["context_mask"][0], [True, True, False])

    def test_batch_matches_scalar(self):
        cache = self.build()
        kwargs = dict(context_genes=["C", "B"], context_roles=[1, 2])
        batch = cache.batch_sample([0, 2, 4], "A", **kwargs)
        for row, index in enumerate([0, 2, 4]):
            single = cache.sample(index, "A", **kwargs)
            for key in batch:
                np.testing.assert_array_equal(batch[key][row], single[key], err_msg=key)

    def test_sparse_matches_dense(self):
        cache = self.build()
        other = build_niche_cache(
            sparse.csr_matrix(self.counts),
            self.genes,
            self.coords,
            context_gene_count=3,
            gene_identity_store=self.identity,
        )
        np.testing.assert_array_equal(cache.context_gene_index, other.context_gene_index)
        for name in ("context_scale_mean", "context_scale_detect", "context_scale_std"):
            np.testing.assert_allclose(getattr(cache, name), getattr(other, name), atol=1e-6)

    def test_single_spot_and_duplicate_coordinates_exclude_self(self):
        one = ring_indices(np.asarray([[0.0, 0.0]], dtype=np.float32), (2, 4, 6, 8), 4.5)
        self.assertEqual(len(one), 1)
        np.testing.assert_array_equal(one[0][0], [0])
        self.assertEqual(len(one[0][1]), 0)

        dup_coords = np.asarray([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        rings = ring_indices(dup_coords, (1, 2, 2, 2), 4.5)
        for spot_idx, spot_rings in enumerate(rings):
            self.assertNotIn(spot_idx, spot_rings[1].tolist())

    def test_identity_canonical_and_ortholog_vocabularies(self):
        self.assertEqual(self.identity.encode("A"), self.identity.encode("a"))
        self.assertEqual(self.identity.encode("unknown"), 0)
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "ortholog.json"
            vocab.write_text(
                json.dumps(
                    {
                        "mode": "ortholog_index",
                        "unknown_id": 0,
                        "embedding_size": 5,
                        "genes": ["SHARED", "H_ONLY", "M_ONLY", "OTHER"],
                        "species_to_gene_id": {
                            "human": {"Hgene": 1, "Halias": 1, "Mgene": 2},
                            "mouse": {"Mgene": 1, "Malias": 1, "Hgene": 3},
                        },
                    }
                )
            )
            with self.assertRaises(ValueError):
                GeneIdentityStore.from_json(vocab)
            human = GeneIdentityStore.from_json(vocab, species="human")
            mouse = GeneIdentityStore.from_json(vocab, species="mouse")
            self.assertEqual(human.encode("Hgene"), mouse.encode("Mgene"))
            self.assertEqual(human.encode("HUMAN:Halias"), 1)
            self.assertEqual(mouse.encode("MOUSE:Malias"), 1)

    def test_canonical_json_normalizes_symbols_and_preserves_first_index(self):
        """Normalize JSON symbols without reassigning their vocabulary positions."""
        genes = [" Actb|alias ", "ACTB", "Gapdh", "Mouse:Actb"]
        with tempfile.TemporaryDirectory() as directory:
            vocab = Path(directory) / "canonical.json"
            for size in (None, 8):
                with self.subTest(embedding_size=size):
                    data = {"mode": "canonical_index", "genes": genes}
                    if size is not None:
                        data["embedding_size"] = size
                    vocab.write_text(json.dumps(data), encoding="utf-8")
                    identity = GeneIdentityStore.from_json(vocab)
                    self.assertEqual(identity.encode("actb"), 1)
                    self.assertEqual(identity.encode("GAPDH"), 3)
                    self.assertEqual(identity.encode("MOUSE:actb"), 4)
                    self.assertEqual(identity.encode("unknown"), 0)
                    self.assertEqual(identity.embedding_size, size or len(genes) + 1)

    def test_candidate_detection_ignores_explicit_sparse_zeros(self):
        """Stored zeros must not make a rarely expressed gene eligible."""
        counts = sparse.csr_matrix(
            ([4.0, 1.0, 0.0, 1.0, 0.0, 2.0], [0, 1, 0, 1, 0, 1], [0, 2, 4, 6]),
            shape=(3, 2),
        )
        expected = _select_candidate_columns(
            sparse.csr_matrix(counts.toarray()), min_detection=0.5, max_candidates=0
        )
        np.testing.assert_array_equal(expected, [1])
        for matrix in (counts, counts.tocsc()):
            with self.subTest(format=matrix.format):
                actual = _select_candidate_columns(matrix, min_detection=0.5, max_candidates=0)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(matrix.nnz, 6)

    def test_equal_identity_target_tokens_are_zeroed_without_refilling(self):
        identity = GeneIdentityStore(embedding_size=3, gene_to_id={"A": 1, "B": 1, "C": 2})
        cache = build_niche_cache(
            self.counts, self.genes, self.coords, context_gene_count=3, gene_identity_store=identity
        )
        batch = cache.batch_sample(
            [0, 2, 4], "A", context_genes=["B", "C", "D"], context_roles=[1, 2, 1]
        )
        np.testing.assert_array_equal(batch["context_mask"], [[False, True, True]] * 3)
        np.testing.assert_array_equal(batch["context_gene_ids"], [[0, 2, 0]] * 3)
        self.assertTrue(np.all(batch["context_features"][:, :, 0] == 0))

    def test_unknown_target_and_empty_batch(self):
        identity = GeneIdentityStore(embedding_size=2, gene_to_id={"A": 1})
        cache = build_niche_cache(
            self.counts, self.genes, self.coords, context_gene_count=3, gene_identity_store=identity
        )
        batch = cache.batch_sample(
            [0, 2], "UNKNOWN", context_genes=["B", "C"], context_roles=[1, 2]
        )
        np.testing.assert_array_equal(batch["context_mask"], [[True, True, False]] * 2)
        empty = cache.batch_sample([], "A", context_genes=["B"], context_roles=[1])
        self.assertEqual(empty["context_features"].shape, (0, 5, 3, 7))

    def test_candidate_genes_and_io_helpers(self):
        explicit = self.build(candidate_genes=["D", "B"])
        np.testing.assert_array_equal(explicit.context_gene_index, [3, 1])
        adata = ad.AnnData(np.ones((2, 2), dtype=np.float32))
        adata.var_names = ["id1", "id2"]
        adata.var["gene_symbol"] = ["A", "B"]
        adata.obsm["spatial"] = np.asarray([[0, 0], [1, 0]], dtype=np.float64)
        self.assertEqual(gene_names(adata), ["id1", "id2"])
        self.assertEqual(gene_names(adata, symbol_column="gene_symbol"), ["A", "B"])
        self.assertEqual(coordinates(adata).dtype, np.float32)

    def test_mixed_species_niche_preserves_columns_and_context_identities(self):
        genes = ["HUMAN:A", "MOUSE:A", "HUMAN:B", "MOUSE:B", "HUMAN:ONLY"]
        counts = np.arange(1, 26, dtype=np.float32).reshape(5, 5)
        identity = GeneIdentityStore.canonical_index(genes)
        for matrix in (counts, sparse.csr_matrix(counts)):
            with self.subTest(sparse=sparse.issparse(matrix)):
                selected = build_niche_cache(
                    matrix, genes, self.coords, gene_identity_store=identity,
                    candidate_genes=["MOUSE:A", "HUMAN:B"],
                )
                np.testing.assert_array_equal(selected.context_gene_index, [1, 2])
                missing = build_niche_cache(
                    matrix, genes, self.coords, gene_identity_store=identity,
                    candidate_genes=["MOUSE:ONLY", "A"],
                )
                self.assertEqual(missing.context_gene_index.size, 0)
                cache = build_niche_cache(
                    matrix, genes, self.coords, context_gene_count=5,
                    gene_identity_store=identity,
                )
                batch = cache.batch_sample(
                    [0, 2, 4], "MOUSE:A",
                    context_genes=["MOUSE:A", "A", "HUMAN:A", "MOUSE:B", "MOUSE:ONLY", "ONLY"],
                    context_roles=[1, 2, 1, 2, 1, 2],
                )
                expected_genes = ["HUMAN:A", "MOUSE:B", "HUMAN:ONLY"]
                np.testing.assert_array_equal(
                    batch["context_gene_ids"],
                    [[*(identity.encode(gene) for gene in expected_genes), 0, 0]] * 3,
                )
                np.testing.assert_array_equal(batch["target_gene_id"], [identity.encode("MOUSE:A")] * 3)
                np.testing.assert_array_equal(batch["context_mask"], [[True, True, True, False, False]] * 3)
                np.testing.assert_array_equal(batch["context_role_ids"], [[1, 2, 2, 0, 0]] * 3)
                expected = np.log1p(counts[:, [0, 3, 4]] * (1.0e4 / counts.sum(axis=1))[:, None])
                np.testing.assert_allclose(batch["context_features"][:, 0, :3, 0], expected[[0, 2, 4]])
                self.assertTrue(np.all(batch["context_features"][:, :, 3:] == 0))

    def test_niche_exact_bare_symbol_takes_priority_over_prefixed_alias(self):
        genes = ["HUMAN:A", "A", "MOUSE:B", "MOUSE:A"]
        cache = build_niche_cache(self.counts, genes, self.coords, candidate_genes=["A", "HUMAN:A"])
        np.testing.assert_array_equal(cache.context_gene_index, [1, 0])
        batch = cache.batch_sample(
            [0], "MOUSE:B", context_genes=["A", "HUMAN:A"], context_roles=[1, 2],
        )
        np.testing.assert_array_equal(
            batch["context_gene_ids"][0, :2],
            [cache.gene_identity_store.encode("A"), cache.gene_identity_store.encode("HUMAN:A")],
        )

    def test_ortholog_niche_resolves_prefixed_and_bare_symbols(self):
        with tempfile.TemporaryDirectory() as directory:
            vocabulary = Path(directory) / "ortholog.json"
            vocabulary.write_text(json.dumps({
                "mode": "ortholog_index", "embedding_size": 4,
                "species_to_gene_id": {"human": {"A": 1, "B": 2, "ONLY": 3}},
            }))
            identity = GeneIdentityStore.from_json(vocabulary, species="human")
        cache = build_niche_cache(
            self.counts[:, :3], ["HUMAN:A", "MOUSE:B", "HUMAN:ONLY"], self.coords,
            context_gene_count=3, gene_identity_store=identity,
            candidate_genes=["MOUSE:A", "HUMAN:B", "MOUSE:ONLY"],
        )
        np.testing.assert_array_equal(cache.context_gene_index, [0, 1, 2])
        batch = cache.batch_sample(
            [0, 2], "MOUSE:A", context_genes=["HUMAN:A", "HUMAN:B", "ONLY"],
            context_roles=[1, 1, 2],
        )
        np.testing.assert_array_equal(batch["context_gene_ids"], [[2, 3, 0]] * 2)
        np.testing.assert_array_equal(batch["context_mask"], [[True, True, False]] * 2)
        np.testing.assert_array_equal(batch["target_gene_id"], [1, 1])

    def test_dual_role_selector_separates_correlation_and_contrast(self):
        # 24 spots on a 6x4 grid split cleanly into left (region 0) and right (region 1)
        coords = np.stack(np.meshgrid(np.arange(6), np.arange(4)), axis=-1).reshape(-1, 2)
        left = coords[:, 0] < 3
        rng = np.random.default_rng(42)
        n = len(coords)
        data = {
            "TARGET": np.where(left, 15.0, 0.0) + rng.uniform(0, 0.2, n),
            "CORR1": np.where(left, 14.0, 0.0) + rng.uniform(0, 0.2, n),
            "CORR2": np.where(left, 12.0, 0.0) + rng.uniform(0, 0.2, n),
            "CONTR1": np.where(~left, 15.0, 0.0) + rng.uniform(0, 0.2, n),
            "CONTR2": np.where(~left, 13.0, 0.0) + rng.uniform(0, 0.2, n),
        }
        for i in range(10):
            data[f"NOISE_{i}"] = rng.uniform(1.0, 4.0, n)
        names = list(data.keys())
        mat = np.column_stack([data[k] for k in names]).astype(np.float32)
        adata = ad.AnnData(mat, obs=pd.DataFrame(index=[f"s{i}" for i in range(n)]), var=pd.DataFrame(index=names))
        adata.obsm["spatial"] = coords.astype(np.float32)

        contexts, roles = select_context_genes(
            adata, ["TARGET"], matrix_layer="X", per_role=2, neighbors=4, tau=1.5
        )
        c_genes = contexts["TARGET"]
        c_roles = roles["TARGET"]
        self.assertNotIn("TARGET", c_genes)
        correlation_set = {g for g, r in zip(c_genes, c_roles) if r == CONTEXT_ROLE_CORRELATION}
        contrast_set = {g for g, r in zip(c_genes, c_roles) if r == CONTEXT_ROLE_CONTRAST}
        self.assertEqual(correlation_set, {"CORR1", "CORR2"})
        self.assertEqual(contrast_set, {"CONTR1", "CONTR2"})
        self.assertTrue(correlation_set.isdisjoint(contrast_set))

    def test_rank_context_genes_excludes_mixed_and_target(self):
        genes = ["T", "CORR_CORE", "CONTR_CORE", "MIXED", "BG1", "BG2", "BG3", "BG4"]
        local = np.array([1.0, 0.9, -0.9, 0.9, 0.01, -0.01, 0.02, -0.02])
        near = np.array([1.0, 0.85, -0.85, -0.9, -0.01, 0.01, -0.02, 0.02])
        selected, roles = rank_context_genes("T", genes, local, near, per_role=2, tau=2.5)
        self.assertNotIn("T", selected)
        self.assertNotIn("MIXED", selected)
        self.assertEqual(selected[0], "CORR_CORE")
        self.assertEqual(roles[0], CONTEXT_ROLE_CORRELATION)
        contrast_genes = [g for g, r in zip(selected, roles) if r == CONTEXT_ROLE_CONTRAST]
        self.assertEqual(contrast_genes[0], "CONTR_CORE")

    def test_deterministic_knn_matches_reference_across_tie_regimes(self):
        def reference_knn(coords, k, spot_ids=None):
            points = np.asarray(coords, dtype=np.float64)
            n = len(points)
            k_eff = min(int(k), max(n - 1, 0))
            out = np.empty((n, k_eff), dtype=np.int64)
            if k_eff == 0:
                return out
            if spot_ids is None:
                ranks = np.arange(n, dtype=np.int64)
            else:
                ids = np.asarray(spot_ids, dtype=object).astype(str)
                ranks = np.argsort(np.argsort(ids, kind="stable"), kind="stable")
            for row, point in enumerate(points):
                squared = np.square(points - point).sum(axis=1)
                candidates = np.arange(n, dtype=np.int64)
                mask = candidates != row
                candidates, squared = candidates[mask], squared[mask]
                order = np.argsort(squared, kind="stable")
                candidates, squared = candidates[order], squared[order]
                start = 0
                while start < len(candidates):
                    end = start + 1
                    while end < len(candidates) and np.isclose(squared[end], squared[start], rtol=1e-12, atol=0.0):
                        end += 1
                    candidates[start:end] = candidates[start:end][
                        np.argsort(ranks[candidates[start:end]], kind="stable")
                    ]
                    start = end
                out[row] = candidates[:k_eff]
            return out

        rng = np.random.default_rng(123)
        # 1. Irregular coordinates (fast path)
        irr = rng.uniform(0.0, 100.0, size=(80, 2))
        # 2. Hexagonal lattice (all-tied 6-neighbor internal ties, no boundary ties)
        hex_pts = []
        for r in range(7):
            for c in range(7):
                hex_pts.append([c + (0.5 if r % 2 else 0.0), r * np.sqrt(3.0) / 2.0])
        hex_coords = np.asarray(hex_pts, dtype=np.float64)
        # 3. Square grid (boundary ties at k=6 and partial internal ties)
        grid = np.stack(np.meshgrid(np.arange(7), np.arange(7)), axis=-1).reshape(-1, 2).astype(np.float64)
        # 4. Duplicate coordinates & near-ties
        dups = np.asarray(
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]],
            dtype=np.float64,
        )
        # 5. 3D near-tie threshold (sensitive to 1-ULP squared-distance rounding)
        base_3d = np.asarray([0.1, 0.2, 0.5], dtype=np.float64)
        coords_3d = np.stack([np.zeros(3), base_3d, base_3d * np.sqrt(1.0 + 1e-12)])
        # 6. Edge cases: n=1, k=0, k=n-1, k=1, duplicate spot_ids
        cases = [
            ("irregular_k6", irr, 6, None),
            ("irregular_k1_ids", irr, 1, [f"spot_{80 - i:03d}" for i in range(len(irr))]),
            ("hex_k6_ids", hex_coords, 6, [f"h_{len(hex_coords) - i:03d}" for i in range(len(hex_coords))]),
            ("square_k6_ids", grid, 6, [f"g_{(i * 17) % len(grid):03d}" for i in range(len(grid))]),
            ("duplicates_k4", dups, 4, ["z", "a", "m", "b", "y", "c", "x"]),
            ("3d_ulp_threshold", coords_3d, 2, ["o", "z", "a"]),
            ("3d_duplicate_ids", coords_3d, 2, ["same", "same", "same"]),
            ("all_neighbors", dups, 10, None),
            ("k_zero", dups, 0, None),
            ("single_spot", np.asarray([[1.0, 2.0]]), 6, ["only"]),
        ]
        for name, pts, k, ids in cases:
            with self.subTest(case=name):
                got = deterministic_knn_indices(pts, k, spot_ids=ids)
                expected = reference_knn(pts, k, spot_ids=ids)
                np.testing.assert_array_equal(got, expected)


class VisiumWorkflowTests(unittest.TestCase):
    """Exercise the callable real-slide workflow without external data or plotting."""

    @classmethod
    def setUpClass(cls):
        """Train a small CPU model and retain its exports for checkpoint tests."""
        import torch
        from examples.workflow_visium import run_workflow
        from wand import ContextConfig, ModelConfig, SupervisionConfig, TrainConfig

        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        coords = np.stack(np.meshgrid(np.arange(8), np.arange(8)), axis=-1).reshape(-1, 2)
        left = coords[:, 0] < 4
        rng = np.random.default_rng(83)
        counts = rng.poisson(2, size=(64, 8)).astype(np.float32)
        counts[:, 0] = left * rng.integers(30, 45, size=64)
        counts[:, 1] = ~left * rng.integers(30, 45, size=64)
        counts[:, 2] = left * rng.integers(7, 12, size=64)
        counts[:, 3] = ~left * rng.integers(7, 12, size=64)
        cls.source = ad.AnnData(
            sparse.csr_matrix(counts),
            obs=pd.DataFrame({"region": np.where(left, "left", "right")},
                             index=[f"spot_{index}" for index in range(64)]),
            var=pd.DataFrame(index=[f"G{index}" for index in range(8)]),
        )
        cls.source.obsm["spatial"] = coords.astype(np.float32)
        cls.path = run_workflow(
            cls.source, output_dir=cls.root / "trained", genes=["G0", "G1"],
            train_options={
                "domain_column": "region",
                "train_config": TrainConfig(epochs=1, batch_size=32, device="cpu", threads=2),
                "model_config": ModelConfig(
                    hidden_dim=16, gene_dim=8, num_heads=2, transformer_layers=1,
                    axial_hidden_dim=8, axial_heads=2, role_capacity=2, dropout=0,
                    axial_ffn_dropout=0,
                ),
                "context_config": ContextConfig(
                    context_gene_count=4, per_role=2, neighbors=4, ring_ks=(2, 4, 8, 12),
                ),
                "supervision_config": SupervisionConfig(
                    k_values=(2,), min_domain_spots=4, block_size=8,
                    n_permutations=49, n_bootstrap=49,
                ),
            },
        )
        cls.checkpoint = cls.root / "trained" / "training" / "model.pt"

    @classmethod
    def tearDownClass(cls):
        """Remove all temporary workflow outputs."""
        cls.temp.cleanup()

    def test_real_training_and_inference_preserve_input_and_count_bounds(self):
        """Run actual training/inference and verify the saved public count layers."""
        self.assertTrue(self.checkpoint.is_file())
        self.assertEqual(self.path.name, "WAND.h5ad")
        result = ad.read_h5ad(self.path)
        self.assertEqual(result.var_names.tolist(), ["G0", "G1"])
        raw = result.layers["raw_counts"].toarray()
        denoised = result.layers["denoised_counts"].toarray()
        np.testing.assert_array_equal(raw, self.source.X[:, :2].toarray())
        np.testing.assert_array_equal(result.X.toarray(), raw)
        np.testing.assert_array_equal(result.obsm["spatial"], self.source.obsm["spatial"])
        self.assertTrue(np.isfinite(denoised).all())
        self.assertTrue((denoised >= 0).all())
        self.assertTrue((denoised <= raw).all())
        self.assertEqual([key for key in self.source.layers if key is not None], [])

    def test_checkpoint_gene_file_and_metrics_export(self):
        """Reuse a checkpoint, select file genes, and write real evaluation tables."""
        from examples.workflow_visium import run_workflow

        genes_file = self.root / "genes.txt"
        genes_file.write_text("# Requested genes\nG1\n\nG0\n", encoding="utf-8")
        output = self.root / "evaluated"
        labels = np.asarray(["0"] * 32 + ["1"] * 32)
        with mock.patch("examples.workflow_visium.train_from_anndata") as train:
            with mock.patch("wand.evaluation.domains.leiden_cluster_matrix",
                            return_value=(labels, {"algorithm": "leiden"})) as cluster:
                path = run_workflow(
                    self.source, output_dir=output, checkpoint=self.checkpoint,
                    genes_file=genes_file, label_key="region", target_clusters=2,
                )
        train.assert_not_called()
        self.assertEqual(ad.read_h5ad(path).var_names.tolist(), ["G1", "G0"])
        self.assertEqual(cluster.call_count, 2)
        self.assertEqual(cluster.call_args.args[1].target_clusters, 2)
        self.assertTrue(cluster.call_args.args[1].sweep)
        metrics = pd.read_csv(output / "evaluation" / "spatial_domain_metrics.csv")
        self.assertEqual(metrics.method.tolist(), ["Raw", "WAND"])
        self.assertEqual(metrics.n_genes.tolist(), [2, 2])
        for filename in ("region_f1.csv", "cluster_labels.csv", "selected_genes.txt"):
            self.assertTrue((output / "evaluation" / filename).is_file())

    def test_real_optional_plotting_supports_coordinate_only_h5ad(self):
        """Save a nonempty spatial comparison without Visium image metadata."""
        try:
            import scanpy
            import matplotlib.pyplot as plt
        except ImportError:
            self.skipTest("Optional Scanpy and Matplotlib packages are not installed.")
        from examples.workflow_visium import run_workflow

        self.assertNotIn("spatial", self.source.uns)
        figures = plt.get_fignums()
        output = self.root / "coordinate_plot"
        with plt.ioff():
            run_workflow(self.source, output_dir=output, checkpoint=self.checkpoint,
                         genes=["G0"], plot_gene="G0")
        plot = output / "spatial_comparison.png"
        self.assertTrue(plot.is_file())
        pixels = plt.imread(plot)
        self.assertGreater(min(pixels.shape[:2]), 100)
        self.assertTrue(np.isfinite(pixels).all())
        self.assertGreater(np.ptp(pixels[..., :3]), 0)
        self.assertEqual(plt.get_fignums(), figures)

    def test_cli_reads_h5ad_and_routes_spaceranger_lazily(self):
        """Route file and Space Ranger CLI inputs without external files or packages."""
        import contextlib
        import io
        import sys
        from examples.workflow_visium import main

        output = self.root / "cli"
        with mock.patch("examples.workflow_visium.ad.read_h5ad", return_value=self.source) as read:
            with mock.patch("examples.workflow_visium.run_workflow", return_value=output) as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--input", "slide.h5ad", "--output-dir", str(output),
                                           "--genes", "G0, G1", "--checkpoint", str(self.checkpoint)]), 0)
        read.assert_called_once_with(Path("slide.h5ad"))
        self.assertIs(run.call_args.args[0], self.source)
        self.assertEqual(run.call_args.kwargs["genes"], ["G0", "G1"])
        scanpy = mock.MagicMock()
        slide = mock.MagicMock()
        scanpy.read_visium.return_value = slide
        with mock.patch.dict(sys.modules, {"scanpy": scanpy}):
            with mock.patch("examples.workflow_visium.run_workflow", return_value=output) as run:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["--spaceranger", "outs", "--output-dir", str(output)]), 0)
        scanpy.read_visium.assert_called_once_with(Path("outs"))
        slide.var_names_make_unique.assert_called_once_with()
        self.assertIs(run.call_args.args[0], slide)
        for args in (["--output-dir", str(output)],
                     ["--input", "slide.h5ad", "--spaceranger", "outs", "--output-dir", str(output)]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(args)

    def test_cli_checkpoint_inference_on_a_synthetic_h5ad(self):
        """Read a real input file and write selected or default-all target genes."""
        import contextlib
        import io
        from examples.workflow_visium import main

        source = self.root / "input.h5ad"
        self.source.write_h5ad(source)
        for option, expected in ((["--genes", "G0,G1"], ["G0", "G1"]),
                                 ([], self.source.var_names.tolist())):
            output = self.root / f"file_cli_{len(expected)}"
            with self.subTest(genes=expected), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--input", str(source), "--checkpoint", str(self.checkpoint),
                                       "--output-dir", str(output), *option]), 0)
            self.assertEqual(ad.read_h5ad(output / "WAND.h5ad").var_names.tolist(), expected)


if __name__ == "__main__":
    unittest.main()
