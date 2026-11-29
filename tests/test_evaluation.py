import importlib.util
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import Mock, patch

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from wand.evaluation import (
    EmbeddingConfig,
    GenePolicy,
    LabelConfig,
    LeidenConfig,
    MethodSpec,
    add_module_score,
    aggregate_cells_to_spots,
    anatomical_iou,
    assign_cells_to_spots,
    calibrated_threshold_f1,
    chimeric_retention_summary,
    embed_matrix,
    evaluate_registered,
    region_auroc,
    region_f1_scores,
    regional_log_contrast,
    run_leiden_sweep,
    run_spatial_domain_eval,
    spatial_pearson,
)
from wand.evaluation.clustering import leiden_on_embedding
from wand.evaluation.domains import extract_matrix_by_genes


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        matrix = rng.uniform(0.0, 0.05, size=(16, 4)).astype(np.float32)
        matrix[:8, :2] += 5.0
        matrix[8:, 2:] += 6.0
        self.raw = ad.AnnData(
            matrix,
            obs=pd.DataFrame(
                {"region": ["Layer1"] * 8 + ["Layer2"] * 7 + [None]},
                index=[f"s{i}" for i in range(16)],
            ),
            var=pd.DataFrame(index=["G1", "G2", "G3", "G4"]),
        )
        other = self.raw[::-1, ::-1].copy()
        other.X = sparse.csr_matrix(other.X)
        self.methods = {"raw": MethodSpec(self.raw), "other": MethodSpec(other)}
        self.label_config = LabelConfig(
            "region",
            ("L1", "L2"),
            label_aliases={"Layer1": "L1", "Layer2": "L2"},
        )

    def test_spatial_pearson_and_regional_log_contrast(self):
        values = np.asarray([[0, 1], [1, 1], [2, 1]], dtype=float)
        rows = spatial_pearson(values, values, gene_names=["varying", "constant"])
        self.assertAlmostEqual(rows[0]["pearson"], 1.0)
        self.assertTrue(np.isnan(rows[1]["pearson"]))

        expr = np.asarray([[10.0, 1.0], [10.0, 1.0], [1.0, 10.0], [1.0, 10.0]])
        contrast = regional_log_contrast(
            expr,
            np.array([True, True, False, False]),
            np.array([False, False, True, True]),
            gene_names=["WM_marker", "L6_marker"],
        )
        self.assertAlmostEqual(contrast[0]["log_ratio"], np.log(10.0), places=5)
        self.assertAlmostEqual(contrast[1]["log_ratio"], -np.log(10.0), places=5)

    def test_spatial_pearson_single_gene_and_validation(self):
        values = np.array([0.0, 1.0, 2.0])
        for estimate in (values * 2, (values * 2)[:, None]):
            with self.subTest(shape=estimate.shape):
                row = spatial_pearson(values, estimate, gene_names=["G1"])[0]
                self.assertEqual(row["gene_name"], "G1")
                self.assertEqual(row["n_spots"], 3)
                self.assertAlmostEqual(row["pearson"], 1.0)
        for estimate in (values[:1], values[None, :], np.ones((3, 2))):
            with self.subTest(shape=estimate.shape):
                with self.assertRaises(ValueError):
                    spatial_pearson(values, estimate)
        for names in ([], ["G1", "G2"]):
            with self.subTest(gene_names=names):
                with self.assertRaises(ValueError):
                    spatial_pearson(values, values, gene_names=names)

    def test_regional_log_contrast_empty_masks_and_validation(self):
        values = np.array([2.0, 4.0])
        for mask_a, mask_b in (([False, False], [True, True]),
                               ([True, True], [False, False]),
                               ([False, False], [False, False])):
            with self.subTest(mask_a=mask_a, mask_b=mask_b):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", RuntimeWarning)
                    row = regional_log_contrast(values, mask_a, mask_b)[0]
                for key, mask in (("region_a_mean", mask_a), ("region_b_mean", mask_b)):
                    if any(mask):
                        self.assertEqual(row[key], 3.0)
                    else:
                        self.assertTrue(np.isnan(row[key]))
                self.assertTrue(np.isnan(row["log_ratio"]))
        for mask_a, mask_b in (([True], [False, True]), ([True, False], [True]),
                               ([[True], [False]], [False, True]),
                               ([True, False], [[False], [True]])):
            with self.subTest(mask_a=mask_a, mask_b=mask_b):
                with self.assertRaises(ValueError):
                    regional_log_contrast(values, mask_a, mask_b)
        for kwargs in ({"gene_names": []}, {"gene_names": ["G1", "G2"]},
                       *({"eps": eps} for eps in (0, -1, np.inf, -np.inf, np.nan))):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError):
                    regional_log_contrast(values, [True, False], [False, True], **kwargs)

    def test_anatomical_iou_and_chimeric_retention_simple_reduction(self):
        res = anatomical_iou([2.0, 1.0, 0.0, 0.0], [True, False, True, False])
        self.assertAlmostEqual(res["iou"], 1.0 / 3.0)
        self.assertEqual(res["intersection"], 1)
        self.assertEqual(res["union"], 3)

        # Matched spots (0, 1) keep 90% of raw; other-species spots (2, 3) drop to 10%
        raw = np.asarray([[10.0, 4.0], [10.0, 6.0], [10.0, 4.0], [10.0, 6.0]])
        wand = np.asarray([[9.0, 3.6], [9.0, 5.4], [1.0, 0.4], [1.0, 0.6]])
        summary = chimeric_retention_summary(
            raw,
            wand,
            matched_tissue_mask=np.array([True, True, False, False]),
            other_species_mask=np.array([False, False, True, True]),
        )
        self.assertAlmostEqual(summary["wand_matched_retention"], 0.9)
        self.assertAlmostEqual(summary["wand_other_retention"], 0.1)
        self.assertAlmostEqual(summary["simple_matched_retention"], 0.5)
        self.assertAlmostEqual(summary["simple_other_retention"], 0.5)
        self.assertEqual(summary["n_genes_outperforming_simple_reduction"], 2)

    def test_anatomical_iou_requires_matching_flattened_shapes(self):
        """Reject mismatched masks, including inputs that NumPy could broadcast."""
        for expression, mask in (
            ([1.0, 0.0], [True]),
            ([1.0], [True, False]),
            ([1.0, 0.0, 2.0], [True, False]),
        ):
            with self.subTest(expression=expression, mask=mask):
                with self.assertRaisesRegex(ValueError, "matching shapes"):
                    anatomical_iou(expression, mask)
        result = anatomical_iou(np.array([[2.0], [0.0]]), [True, False])
        self.assertEqual(result["iou"], 1.0)

    def test_sparse_single_gene_metrics_and_shape_validation(self):
        scores = sparse.csr_matrix([[3.0], [2.0], [0.0], [0.0]])
        target = [True, True, False, False]
        self.assertEqual(anatomical_iou(scores, target)["iou"], 1.0)
        self.assertEqual(region_auroc(scores, target), 1.0)
        self.assertEqual(region_auroc(scores, target, background_mask=[False, False, True, False]), 1.0)
        self.assertEqual(calibrated_threshold_f1(scores, target), (1.0, 2.0))
        for metric in (anatomical_iou, region_auroc, calibrated_threshold_f1):
            for mask in ([True], [True] * 5):
                with self.subTest(metric=metric.__name__, mask=mask):
                    with self.assertRaisesRegex(ValueError, "matching shapes"):
                        metric(scores, mask)
        for background in ([False], [False] * 5):
            with self.subTest(background=background):
                with self.assertRaises(ValueError):
                    region_auroc(scores, target, background_mask=background)

    def test_chimeric_retention_background_and_validation(self):
        raw = np.array([10.0, 10.0, 80.0, 100.0])
        denoised = np.array([9.0, 1.0, 0.0, 100.0])
        masks = {"matched_tissue_mask": [True, False, False, False],
                 "other_species_mask": [False, True, False, False]}
        without = chimeric_retention_summary(raw, denoised, **masks)
        with_background = chimeric_retention_summary(
            raw, denoised, **masks, background_mask=[False, False, True, False]
        )
        self.assertEqual(without["simple_matched_retention"], 0.5)
        self.assertEqual(without["simple_other_retention"], 0.5)
        self.assertEqual(with_background["simple_matched_retention"], 0.1)
        self.assertEqual(with_background["simple_other_retention"], 0.1)
        self.assertEqual(without["n_genes_outperforming_simple_reduction"], 1)
        self.assertEqual(with_background["n_genes_outperforming_simple_reduction"], 0)
        for summary in (without, with_background):
            self.assertEqual(summary["wand_matched_retention"], 0.9)
            self.assertEqual(summary["wand_other_retention"], 0.1)
        with self.assertRaises(ValueError):
            chimeric_retention_summary(raw, denoised[:1], **masks)
        for key in (*masks, "background_mask"):
            for invalid in ([True], [[True], [False], [False], [False]]):
                with self.subTest(mask=key, invalid=invalid):
                    with self.assertRaises(ValueError):
                        chimeric_retention_summary(raw, denoised, **{**masks, key: invalid})

    def test_region_auroc_module_score_and_calibrated_f1(self):
        target = np.array([True, True, True, False, False, False])
        scores = np.array([5.0, 4.0, 3.0, 1.0, 0.5, 0.0])
        self.assertAlmostEqual(region_auroc(scores, target), 1.0)
        best_f1, thresh = calibrated_threshold_f1(scores, target)
        self.assertAlmostEqual(best_f1, 1.0)
        self.assertAlmostEqual(thresh, 3.0)

        # AddModuleScore separates target region enriched in SIG0..SIG2
        rng = np.random.default_rng(7)
        mat = rng.uniform(0.0, 0.5, size=(12, 20))
        mat[:6, :3] += 4.0
        genes = [f"SIG{i}" for i in range(3)] + [f"BG{i}" for i in range(17)]
        mod = add_module_score(mat, genes, ["SIG0", "SIG1", "SIG2"], n_bins=4, ctrl_size=3, seed=7)
        self.assertGreater(mod[:6].mean(), mod[6:].mean())
        f1, _ = calibrated_threshold_f1(mod, np.array([True] * 6 + [False] * 6))
        self.assertAlmostEqual(f1, 1.0)

    def test_gene_lookup_prefers_exact_then_first_case_insensitive_match(self):
        matrix = np.array([[2.0, 8.0, 0.0], [4.0, 10.0, 0.0]])
        names = ["GeneA", "GENEA", "Background"]
        for gene, expected in (("GeneA", [-2.0, -1.0]), ("GENEA", [7.0, 8.0]),
                               ("genea", [-2.0, -1.0])):
            with self.subTest(gene=gene):
                np.testing.assert_allclose(
                    add_module_score(matrix, names, [gene], n_bins=1), expected
                )
        for invalid_names in (names[:2], names + ["Extra"]):
            with self.assertRaises(ValueError):
                add_module_score(matrix, invalid_names, ["GeneA"])
        for values in (matrix, sparse.csr_matrix(matrix)):
            data = ad.AnnData(values, var=pd.DataFrame(index=names))
            selected = extract_matrix_by_genes(data, "X", ["GENEA", "GeneA", "genea"])
            if sparse.issparse(selected):
                selected = selected.toarray()
            np.testing.assert_array_equal(selected, [[8, 2, 2], [10, 4, 4]])

    def test_domain_eval_infers_labels_and_uses_default_configs(self):
        if importlib.util.find_spec("scanpy") is None:
            self.skipTest("scanpy is not installed")
        result = run_spatial_domain_eval(self.methods, LabelConfig("region"))
        self.assertEqual(result.selected_genes, ["G1", "G2", "G3", "G4"])
        self.assertEqual(result.metrics["method"].tolist(), ["raw", "other"])
        self.assertTrue(np.isfinite(result.metrics[["ari", "macro_f1"]].to_numpy()).all())
        for method in self.methods:
            self.assertEqual(result.region_f1.loc[result.region_f1["method"] == method, "region"].tolist(),
                             ["Layer1", "Layer2"])
        self.assertEqual(result.cluster_labels["valid_manual_label"].tolist(), [True] * 15 + [False])
        missing = self.raw.copy()
        missing.obs["region"] = "NA"
        with self.assertRaises(ValueError):
            run_spatial_domain_eval({"raw": MethodSpec(missing)}, LabelConfig("region"))

    def test_region_f1_scores_and_leiden_domain_eval(self):
        if importlib.util.find_spec("scanpy") is None:
            self.skipTest("scanpy is not installed")
        per_region = region_f1_scores(
            ["L1", "L1", "L2", "L2"], [1, 1, 0, 0], regions=("L1", "L2")
        )
        self.assertEqual(per_region, {"L1": 1.0, "L2": 1.0})

        with tempfile.TemporaryDirectory() as directory:
            result = run_spatial_domain_eval(
                self.methods,
                self.label_config,
                GenePolicy(mode="intersection"),
                LeidenConfig(n_neighbors=4, resolution=0.5, seed=19),
                EmbeddingConfig(n_components=2, seed=19),
                output_dir=directory,
            )
            self.assertEqual(result.selected_genes, ["G1", "G2", "G3", "G4"])
            np.testing.assert_allclose(result.metrics["ari"], [1.0, 1.0])
            np.testing.assert_allclose(result.metrics["macro_f1"], [1.0, 1.0])
            self.assertEqual(
                sorted(p.name for p in Path(directory).iterdir()),
                ["cluster_labels.csv", "region_f1.csv", "selected_genes.txt", "spatial_domain_metrics.csv"],
            )

    def test_single_gene_sparse_embedding_and_leiden_sweep(self):
        dense = self.raw[:, ["G1"]].copy()
        csr = dense.copy()
        csr.X = sparse.csr_matrix(csr.X)
        embedding = EmbeddingConfig(n_components=2, seed=19)
        np.testing.assert_array_equal(embed_matrix(csr.X, embedding), embed_matrix(dense.X, embedding))

        counts = [2, 3, 3, 4, 3, 3, 3, 3, 4]
        labels, selection = run_leiden_sweep(
            candidates=range(1, 10),
            run_one=lambda r: np.arange(12) % counts[int(r) - 1],
            config=LeidenConfig(
                target_clusters=3,
                sweep=True,
                exact_selector="widest_exact_plateau_midpoint",
                require_exact=True,
            ),
        )
        np.testing.assert_array_equal(labels, np.arange(12) % 3)
        self.assertEqual(selection["leiden_resolution"], 6.0)

        with self.assertRaises(ValueError):
            run_spatial_domain_eval(
                self.methods,
                LabelConfig("region", ("NONEXISTENT",)),
                GenePolicy(mode="intersection"),
                LeidenConfig(n_neighbors=4, resolution=0.5, seed=19),
                EmbeddingConfig(n_components=2, seed=19),
            )

    def test_embedding_rejects_insufficient_spots_or_genes(self):
        """Reject empty inputs and single-spot inputs before decomposition."""
        for shape, message in (
            ((0, 2), "at least 2"),
            ((1, 2), "at least 2"),
            ((2, 0), "at least 1"),
        ):
            for sparse_input in (False, True):
                with self.subTest(shape=shape, sparse=sparse_input):
                    matrix = np.empty(shape, dtype=np.float32)
                    if sparse_input:
                        matrix = sparse.csr_matrix(matrix)
                    with self.assertRaisesRegex(ValueError, message):
                        embed_matrix(matrix, EmbeddingConfig())

    def test_embedding_clamps_components_for_dense_and_sparse_inputs(self):
        """Keep component counts within both matrix dimensions and above zero."""
        for shape in ((2, 3), (4, 2), (4, 1)):
            values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
            for sparse_input in (False, True):
                matrix = sparse.csr_matrix(values) if sparse_input else values
                for requested in (-2, 0, 1, 30):
                    with self.subTest(shape=shape, sparse=sparse_input, requested=requested):
                        result = embed_matrix(matrix, EmbeddingConfig(n_components=requested))
                        expected = max(1, min(requested, shape[1], shape[0] - 1))
                        self.assertEqual(result.shape, (shape[0], expected))
                        self.assertEqual(result.dtype, np.float32)
                        self.assertTrue(np.isfinite(result).all())

    def test_first_exact_sweep_stops_at_first_match(self):
        run_one = Mock(side_effect=lambda resolution: np.arange(12) % int(resolution + 1))
        labels, metadata = run_leiden_sweep(
            candidates=[1, 2, 3],
            run_one=run_one,
            config=LeidenConfig(target_clusters=3, sweep=True),
        )
        np.testing.assert_array_equal(labels, np.arange(12) % 3)
        self.assertEqual([call.args[0] for call in run_one.call_args_list], [1.0, 2.0])
        self.assertEqual(metadata["leiden_selection_mode"], "first_exact")
        self.assertEqual(metadata["leiden_selected_trace_index"], 1)

    def test_first_exact_sweep_refinement_and_fallback(self):
        labels, metadata = run_leiden_sweep(
            candidates=[0.2, 0.6],
            run_one=lambda resolution: np.arange(12) % (2 if resolution < 0.3 else 4 if resolution > 0.5 else 3),
            config=LeidenConfig(target_clusters=3, sweep=True, require_exact=True),
        )
        np.testing.assert_array_equal(labels, np.arange(12) % 3)
        self.assertEqual(metadata["leiden_selection_mode"], "refined_exact")
        self.assertEqual(metadata["leiden_resolution"], 0.4)
        self.assertIsNone(metadata["leiden_selected_trace_index"])

        labels, metadata = run_leiden_sweep(
            candidates=[1, 2],
            run_one=lambda resolution: np.arange(12) % (4 if resolution == 1 else 2),
            config=LeidenConfig(target_clusters=3, sweep=True),
        )
        np.testing.assert_array_equal(labels, np.arange(12) % 4)
        self.assertEqual(metadata["leiden_selection_mode"], "approximate_fallback")
        self.assertEqual(metadata["leiden_selected_trace_index"], 0)
        with self.assertRaisesRegex(ValueError, "did not find any exact"):
            run_leiden_sweep(
                candidates=[1, 2],
                run_one=lambda resolution: np.arange(12) % (4 if resolution == 1 else 2),
                config=LeidenConfig(target_clusters=3, sweep=True, require_exact=True),
            )

    def test_explicit_leidenalg_matches_scanpy_and_preserves_other_warnings(self):
        if importlib.util.find_spec("scanpy") is None:
            self.skipTest("scanpy is not installed")
        import scanpy as sc

        config = LeidenConfig(n_neighbors=4, resolution=0.5, seed=19)
        z = embed_matrix(self.raw.X, EmbeddingConfig(n_components=2, seed=19))
        expected = ad.AnnData(X=np.zeros((z.shape[0], 1), dtype=np.float32))
        expected.obsm["X_pca"] = z
        sc.pp.neighbors(expected, n_neighbors=4, use_rep="X_pca", random_state=19)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            sc.tl.leiden(expected, resolution=0.5, random_state=19)

        original_leiden = sc.tl.leiden

        def run_with_unrelated_warning(*args, **kwargs):
            warnings.warn("Unrelated future behavior", FutureWarning)
            return original_leiden(*args, **kwargs)

        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with patch.object(sc.tl, "leiden", side_effect=run_with_unrelated_warning) as run:
                labels, metadata = leiden_on_embedding(z, config)
        np.testing.assert_array_equal(labels, expected.obs["leiden"].astype(str).astype(int).to_numpy())
        self.assertEqual(run.call_args.kwargs["flavor"], "leidenalg")
        future_messages = [str(item.message) for item in captured if issubclass(item.category, FutureWarning)]
        self.assertEqual(future_messages, ["Unrelated future behavior"])
        self.assertEqual(metadata, {"algorithm": "leiden", "leiden_resolution": 0.5})

    def test_registered_gene_lookup_preserves_requested_names_and_full_library_depth(self):
        spots = ["s0", "s1", "s2", "s3"]
        raw = ad.AnnData(
            sparse.csr_matrix(np.asarray([[2, 8, 10], [12, 3, 15], [8, 12, 20], [1, 1, 98]], dtype=np.float32)),
            obs=pd.DataFrame(index=spots),
            var=pd.DataFrame(index=["GeneA", "GeneB", "Background"]),
        )[:, [2, 1, 0]].copy()
        estimate = ad.AnnData(
            np.asarray([[1, 4], [6, 1], [6, 8], [1000, 1000]], dtype=np.float32),
            obs=pd.DataFrame(index=spots),
            var=pd.DataFrame(index=["GENEA", "GENEB"]),
        )
        estimate.layers["denoised_counts"] = estimate.X.copy()
        estimate = estimate[::-1, :].copy()
        reference = ad.AnnData(
            np.asarray([[3, 2], [1, 5], [4, 1], [900, 900]], dtype=np.float32),
            obs=pd.DataFrame({"reference_valid": [True, True, True, False]}, index=spots),
            var=pd.DataFrame(index=["GeneA", "GeneB"]),
        )
        reference.layers["mean_count_per_cell"] = reference.X.copy()
        reference = reference[[2, 0, 3, 1], [1, 0]].copy()
        reference_values = np.asarray([[3, 2], [1, 5], [4, 1]], dtype=np.float32)
        cp10k = {
            "Raw": np.asarray([[1000, 4000], [4000, 1000], [2000, 3000]], dtype=np.float32),
            "WAND": np.asarray([[500, 2000], [2000, 10000 / 30], [1500, 2000]], dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = {"raw": raw, "estimate": estimate, "reference": reference}
            paths = {f"{label}_path": root / f"{label}.h5ad" for label in sources}
            for label, source in sources.items():
                source.write_h5ad(paths[f"{label}_path"])
            for genes in (["GENEA", "GENEB"], ["GeneA", "GeneB"], ["GeneB", "GeneA"]):
                with self.subTest(genes=genes):
                    output = root / "out"
                    frame = evaluate_registered(**paths, genes=genes, output_dir=output)
                    saved = pd.read_csv(output / "metrics.csv")
                    pd.testing.assert_frame_equal(saved, frame)
                    indices = [0 if gene.upper() == "GENEA" else 1 for gene in genes]
                    for method, values in cp10k.items():
                        rows = frame[frame["method"] == method]
                        self.assertEqual(rows["gene_name"].tolist(), genes)
                        self.assertEqual(rows["n_spots"].tolist(), [3, 3])
                        expected = [np.corrcoef(reference_values[:, i], values[:, i])[0, 1] for i in indices]
                        np.testing.assert_allclose(rows["pearson"], expected, rtol=0, atol=1e-12)
                        np.testing.assert_allclose(rows["estimate_sum"], values[:, indices].astype(np.float64).sum(axis=0))
            for label, source in sources.items():
                with self.subTest(missing_from=label):
                    missing = source.copy()
                    missing.var_names = ["Other" if gene.upper() == "GENEB" else gene for gene in source.var_names]
                    missing.write_h5ad(paths[f"{label}_path"])
                    with self.assertRaisesRegex(KeyError, f"{label}.*GeneB"):
                        evaluate_registered(**paths, genes=["GeneA", "GeneB"], output_dir=root / "missing")
                    source.write_h5ad(paths[f"{label}_path"])
            with self.assertRaisesRegex(KeyError, "raw.*Absent.*Missing"):
                evaluate_registered(**paths, genes=["Absent", "Missing"], output_dir=root / "missing")

    def test_registered_in_memory_with_optional_layers_validity_and_output(self):
        raw = self.raw.copy()
        estimate = raw.copy()
        estimate.X = raw.X * 0.5
        estimate.layers["denoised_counts"] = np.zeros_like(raw.X)
        reference_values = raw.X / raw.X.sum(axis=1, keepdims=True) * 1.0e4
        for reference_layer, output_kwargs in (("mean_count_per_cell", {"output_dir": None}), ("X", {})):
            with self.subTest(reference_layer=reference_layer):
                reference = raw.copy()
                reference.X = reference_values if reference_layer == "X" else np.zeros_like(raw.X)
                reference.layers["mean_count_per_cell"] = (
                    reference_values if reference_layer == "mean_count_per_cell" else np.zeros_like(raw.X)
                )
                with patch.object(ad, "read_h5ad", side_effect=AssertionError("Unexpected disk read")), \
                     patch.object(pd.DataFrame, "to_csv", side_effect=AssertionError("Unexpected CSV write")):
                    frame = evaluate_registered(
                        raw_path=raw,
                        estimate_path=estimate[::-1, ::-1],
                        reference_path=reference[:, ::-1],
                        genes=["G1", "G2"],
                        estimate_layer="X",
                        reference_layer=reference_layer,
                        valid_column=None,
                        **output_kwargs,
                    )
                self.assertEqual(frame["method"].tolist(), ["Raw", "Raw", "WAND", "WAND"])
                self.assertEqual(frame["n_spots"].tolist(), [raw.n_obs] * 4)
                np.testing.assert_allclose(frame["pearson"], 1.0, atol=1e-6)
                np.testing.assert_allclose(frame["estimate_sum"].to_numpy()[2:],
                                           frame["estimate_sum"].to_numpy()[:2] * 0.5)

    def test_registered_missing_validity_column_lists_available_columns(self):
        reference = self.raw.copy()
        reference.obs["quality"] = True
        for column in ("reference_valid", "custom_valid"):
            with self.subTest(column=column):
                with self.assertRaises(KeyError) as raised:
                    evaluate_registered(
                        raw_path=self.raw,
                        estimate_path=self.raw,
                        reference_path=reference,
                        genes=["G1"],
                        valid_column=column,
                    )
                message = str(raised.exception)
                self.assertIn(column, message)
                self.assertIn("reference.obs", message)
                self.assertIn("Available columns", message)
                self.assertIn("region", message)
                self.assertIn("quality", message)

    def test_registered_missing_reference_spots_identifies_input_and_names(self):
        reference = self.raw.copy()
        reference.obs["reference_valid"] = True
        reference.obs.loc[["s2", "s3"], "reference_valid"] = False
        for source_name in ("raw", "estimate"):
            with self.subTest(source=source_name):
                sources = {"raw_path": self.raw, "estimate_path": self.raw}
                sources[f"{source_name}_path"] = self.raw[[
                    index for index in range(self.raw.n_obs) if index not in (2, 3)
                ]].copy()
                with self.assertRaises(KeyError) as raised:
                    evaluate_registered(
                        **sources,
                        reference_path=reference,
                        genes=["G1"],
                    )
                message = str(raised.exception)
                self.assertIn("Missing 2 reference spots", message)
                self.assertIn(f"{source_name}.obs_names", message)
                self.assertIn("s2", message)
                self.assertIn("s3", message)

    def test_registered_custom_validity_column_and_layers(self):
        raw = self.raw.copy()
        raw.layers["observed"] = raw.X.copy()
        estimate = self.raw.copy()
        estimate.layers["adjusted"] = estimate.X * 0.5
        reference = self.raw.copy()
        reference.layers["reference_counts"] = reference.X.copy()
        reference.obs["quality"] = [True] * 8 + [False] * 8
        metrics = evaluate_registered(
            raw_path=raw[::-1],
            estimate_path=estimate[::-1],
            reference_path=reference,
            genes=["G1", "G2"],
            raw_layer="observed",
            estimate_layer="adjusted",
            reference_layer="reference_counts",
            valid_column="quality",
        )
        self.assertEqual(metrics["n_spots"].tolist(), [8] * 4)
        self.assertTrue(np.isfinite(metrics["pearson"]).all())
        np.testing.assert_allclose(
            metrics["estimate_sum"].to_numpy()[2:],
            metrics["estimate_sum"].to_numpy()[:2] * 0.5,
        )

    def test_scanpy_dependent_tests_skip_when_scanpy_is_missing(self):
        methods = (
            self.test_domain_eval_infers_labels_and_uses_default_configs,
            self.test_region_f1_scores_and_leiden_domain_eval,
            self.test_explicit_leidenalg_matches_scanpy_and_preserves_other_warnings,
        )
        for method in methods:
            with self.subTest(method=method.__name__):
                with patch("importlib.util.find_spec", return_value=None) as find_spec:
                    with self.assertRaisesRegex(unittest.SkipTest, "scanpy is not installed"):
                        method()
                find_spec.assert_called_once_with("scanpy")

    def test_aggregate_cells_to_spots_and_evaluate_registered(self):
        spot_coords = np.asarray([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]], dtype=np.float32)
        spot_ids = ["s0", "s1", "s2", "s3"]
        # 2 cells near s0, 2 cells near s1, 2 cells near s2, 1 cell near s3, 1 cell outside radius
        cell_coords = np.asarray(
            [
                [0.1, 0.0],
                [-0.2, 0.1],
                [10.1, 0.0],
                [9.9, 0.1],
                [20.2, 0.0],
                [19.8, -0.1],
                [30.1, 0.0],
                [100.0, 100.0],
            ],
            dtype=np.float32,
        )
        cell_counts = np.asarray(
            [
                [2.0, 0.0],
                [4.0, 2.0],
                [6.0, 4.0],
                [8.0, 6.0],
                [10.0, 8.0],
                [12.0, 10.0],
                [1.0, 1.0],
                [99.0, 99.0],
            ],
            dtype=np.float32,
        )
        assigned_cells, assigned_spots, distances = assign_cells_to_spots(
            cell_coords, spot_coords, spot_radius=1.0
        )
        np.testing.assert_array_equal(assigned_cells, [0, 1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(assigned_spots, [0, 0, 1, 1, 2, 2, 3])
        self.assertTrue(np.all(distances <= 1.0))

        ref_dense = aggregate_cells_to_spots(
            cell_coords,
            cell_counts,
            spot_coords,
            spot_radius=1.0,
            gene_names=["G1", "G2"],
            spot_ids=spot_ids,
            min_reference_cells=2,
        )
        ref_sparse = aggregate_cells_to_spots(
            cell_coords,
            sparse.csr_matrix(cell_counts),
            spot_coords,
            spot_radius=1.0,
            gene_names=["G1", "G2"],
            spot_ids=spot_ids,
            min_reference_cells=2,
        )
        np.testing.assert_array_equal(ref_dense.obs["reference_cell_count"].to_numpy(), [2, 2, 2, 1])
        np.testing.assert_array_equal(
            ref_dense.obs["reference_valid"].to_numpy(), [True, True, True, False]
        )
        np.testing.assert_allclose(
            ref_dense.layers["mean_count_per_cell"],
            [[3.0, 1.0], [7.0, 5.0], [11.0, 9.0], [1.0, 1.0]],
        )
        np.testing.assert_allclose(
            ref_dense.layers["mean_count_per_cell"],
            ref_sparse.layers["mean_count_per_cell"],
        )

        # Empty cells edge case & invalid radius check
        empty_ref = aggregate_cells_to_spots(
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
            spot_coords,
            spot_radius=1.0,
            gene_names=["G1", "G2"],
            spot_ids=spot_ids,
        )
        self.assertFalse(empty_ref.obs["reference_valid"].any())
        with self.assertRaises(ValueError):
            assign_cells_to_spots(cell_coords, spot_coords, spot_radius=0.0)

        # Closed loop with evaluate_registered
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ref_path = root / "ref.h5ad"
            ref_dense.write_h5ad(ref_path)
            raw_adata = ad.AnnData(
                X=np.asarray([[10.0, 10.0], [10.0, 10.0], [10.0, 10.0], [10.0, 10.0]], dtype=np.float32),
                obs=pd.DataFrame(index=spot_ids),
                var=pd.DataFrame(index=["G1", "G2"]),
            )
            raw_path = root / "raw.h5ad"
            raw_adata.write_h5ad(raw_path)
            est_adata = raw_adata.copy()
            est_adata.layers["denoised_counts"] = np.asarray(
                [[3.0, 1.0], [7.0, 5.0], [11.0, 9.0], [0.0, 0.0]], dtype=np.float32
            )
            est_path = root / "wand.h5ad"
            est_adata.write_h5ad(est_path)
            metrics = evaluate_registered(
                raw_path=raw_path,
                estimate_path=est_path,
                reference_path=ref_path,
                genes=["G1", "G2"],
                output_dir=root / "out",
            )
            wand_rows = metrics[metrics["method"] == "WAND"]
            np.testing.assert_allclose(wand_rows["pearson"].to_numpy(), [1.0, 1.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
