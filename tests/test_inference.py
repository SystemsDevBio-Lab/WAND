import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from wand.data import GeneIdentityStore, canonical_symbol, select_context_genes
from wand.cli import run_inference
from wand.inference import (
    WANDPredictor,
    adjust_counts,
    build_adjusted_adata,
    load_context_map,
)
from wand.model import build_model, save_model_checkpoint
from wand.inference.predictor import _target_gene_totals, _validate_inference_matrix

_demo_path = Path(__file__).resolve().parents[1] / "examples" / "run_demo.py"
_demo_spec = importlib.util.spec_from_file_location("wand_demo", _demo_path)
_demo = importlib.util.module_from_spec(_demo_spec)
_demo_spec.loader.exec_module(_demo)


class InferenceTests(unittest.TestCase):
    def test_count_adjustment_bounds_and_gradients(self):
        raw = torch.tensor([0.0, 2.0, 20.0, 10.0], dtype=torch.float32)
        result = adjust_counts(
            raw_counts=raw,
            c_exist=torch.tensor([0.0, 0.2, 0.8, 1.0]),
            c_local=torch.tensor([0.0, 0.4, 0.4, 1.0]),
            c_meso=torch.tensor([0.0, 0.8, 0.0, 1.0]),
            p_hard_negative=torch.tensor([1.0, 0.2, 0.8, 0.5]),
            p_negative=torch.tensor([0.0, 0.3, 0.6, 0.5]),
        )
        torch.testing.assert_close(result, torch.tensor([0.0, 1.4, 10.0, 10.0]))

        support = torch.tensor([0.2], requires_grad=True)
        negative = torch.tensor([0.3], requires_grad=True)
        out = adjust_counts(
            raw_counts=torch.tensor([10.0]),
            c_exist=support,
            c_local=torch.tensor([0.4]),
            c_meso=torch.tensor([0.8]),
            p_hard_negative=negative,
            p_negative=torch.tensor([0.2]),
        )
        out.sum().backward()
        torch.testing.assert_close(support.grad, torch.tensor([2.5]))
        torch.testing.assert_close(negative.grad, torch.tensor([-6.0]))

    def test_export_preserves_sparse_obsm_and_layers(self):
        """Preserve coordinate embeddings, count layers, and independent Visium metadata."""
        source = ad.AnnData(
            X=sparse.csr_matrix(np.array([[2, 8], [0, 10]], dtype=np.float32)),
            obs=pd.DataFrame({"label": ["a", "b"]}, index=["s1", "s2"]),
            var=pd.DataFrame({"symbol": ["A", "B"]}, index=["A", "B"]),
        )
        source.layers["raw_counts"] = source.X.copy()
        source.obsm["spatial"] = np.array([[0, 0], [1, 0]], dtype=np.float32)
        source.obsm["sparse_embed"] = sparse.csr_matrix(np.array([[1.0], [2.0]], dtype=np.float32))
        source.uns["spatial"] = {
            "library": {
                "images": {"hires": np.ones((2, 2, 3), dtype=np.uint8)},
                "scalefactors": {"tissue_hires_scalef": 0.5},
            }
        }
        scores = {
            key: np.zeros((2, 1), dtype=np.float32)
            for key in ("C_exist", "C_local", "C_meso", "P_hard_negative", "P_negative", "uncertainty")
        }
        scores["P_hard_negative"][:] = 0.5
        result = build_adjusted_adata(source, genes=["A"], niche_outputs=scores, matrix_layer="raw_counts")
        np.testing.assert_array_equal(result.X.toarray().ravel(), [2, 0])
        np.testing.assert_allclose(result.layers["denoised_counts"].toarray().ravel(), [1, 0])
        self.assertTrue(sparse.issparse(result.obsm["sparse_embed"]))
        exported = result.uns["spatial"]["library"]
        np.testing.assert_array_equal(exported["images"]["hires"], 1)
        self.assertEqual(exported["scalefactors"]["tissue_hires_scalef"], 0.5)
        exported["images"]["hires"][:] = 0
        exported["scalefactors"]["tissue_hires_scalef"] = 1.0
        np.testing.assert_array_equal(source.uns["spatial"]["library"]["images"]["hires"], 1)
        self.assertEqual(source.uns["spatial"]["library"]["scalefactors"]["tissue_hires_scalef"], 0.5)

        source.uns["spatial"] = {}
        empty = build_adjusted_adata(source, genes=["A"], niche_outputs=scores)
        self.assertIn("spatial", empty.uns)
        self.assertEqual(empty.uns["spatial"], {})
        del source.uns["spatial"]
        absent = build_adjusted_adata(source, genes=["A"], niche_outputs=scores)
        self.assertNotIn("spatial", absent.uns)

    def test_end_to_end_predictor_auto_context_and_csv_map(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(7)
        coords = np.stack(np.meshgrid(np.arange(6), np.arange(4)), axis=-1).reshape(-1, 2).astype(np.float32)
        genes = [f"G{i}" for i in range(12)]
        counts = rng.poisson(3.0, size=(len(coords), len(genes))).astype(np.float32)
        adata = ad.AnnData(
            sparse.csr_matrix(counts),
            obs=pd.DataFrame(index=[f"s{i}" for i in range(len(coords))]),
            var=pd.DataFrame(index=genes),
        )
        adata.obsm["spatial"] = coords
        identity = GeneIdentityStore.canonical_index(genes)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vocab_path = root / "vocab.json"
            vocab_path.write_text(
                json.dumps(
                    {
                        "mode": "canonical_index",
                        "unknown_id": 0,
                        "genes": genes,
                        "embedding_size": identity.embedding_size,
                    }
                )
            )
            cfg = {
                "hidden_dim": 16,
                "gene_dim": 8,
                "num_heads": 4,
                "transformer_layers": 1,
                "dropout": 0.0,
                "gene_embedding_size": identity.embedding_size,
                "axial_hidden_dim": 8,
                "axial_heads": 2,
                "role_capacity": 4,
                "axial_ffn_dropout": 0.0,
                "context_gene_count": 8,
                "gene_vocabulary": vocab_path.name,
            }
            model = build_model(cfg, device="cpu")
            ckpt_path = save_model_checkpoint(root / "wand.pt", model, cfg, completed_epoch=1)

            predictor = WANDPredictor(checkpoint=ckpt_path, device="cpu")
            adjusted, scores = predictor.denoise_adata(
                adata, genes=["G0", "G1"], matrix_layer="X", per_role=4, batch_size=8
            )
            self.assertEqual(adjusted.shape, (len(coords), 2))
            self.assertEqual(scores["C_exist"].shape, (len(coords), 2))
            raw = adjusted.layers["raw_counts"].toarray()
            den = adjusted.layers["denoised_counts"].toarray()
            self.assertTrue(((den >= 0.0) & (den <= raw)).all())
            self.assertTrue((den[raw == 0] == 0).all())

            # Empty spots check
            cache = predictor.build_niche_cache(
                adata=adata, contexts={"G0": ["G1", "G2"]}, matrix_layer="X"
            )
            empty = predictor.predict_gene(
                cache=cache, gene="G0", context_genes=["G1", "G2"], context_roles=[1, 2], spots=[]
            )
            self.assertEqual(empty["C_exist"].shape, (0,))

            # CSV loader order check
            csv_path = root / "ctx.csv"
            pd.DataFrame(
                [
                    {"slide_id": "s1", "target_gene": "ENSG001.2|alias", "context_gene": "G1", "context_role": "correlation"},
                    {"slide_id": "s1", "target_gene": "ENSG001.2|alias", "context_gene": "G2", "context_role": "contrast"},
                ]
            ).to_csv(csv_path, index=False)
            contexts, roles = load_context_map(csv_path, "s1", ["ENSG001.2"])
            key = canonical_symbol("ENSG001.2")
            self.assertEqual(contexts[key], ("G1", "G2"))
            self.assertEqual(roles[key], (1, 2))

    def test_demo_writes_valid_adjusted_h5ad(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            path = _demo.run_demo(directory, seed=42)
            result = ad.read_h5ad(path)
            self.assertEqual(result.shape, (49, 3))
            raw = result.layers["raw_counts"].toarray()
            adjusted = result.layers["denoised_counts"].toarray()
            self.assertTrue(np.isfinite(adjusted).all())
            self.assertTrue(((adjusted >= 0) & (adjusted <= raw)).all())
            self.assertTrue((adjusted[raw == 0] == 0).all())


class InferenceGuardrailTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        genes = [f"G{i}" for i in range(12)]
        counts = np.random.default_rng(71).poisson(3.0, (12, 12)).astype(np.float32)
        counts[:, [0, 2]] = 0
        self.source = ad.AnnData(
            sparse.csr_matrix(counts),
            obs=pd.DataFrame({"region": ["a"] * 12}, index=[f"s{i}" for i in range(12)]),
            var=pd.DataFrame(index=genes),
        )
        self.source.obsm["spatial"] = np.stack(np.meshgrid(np.arange(4), np.arange(3)), axis=-1).reshape(-1, 2)
        identity = GeneIdentityStore.canonical_index(genes)
        (root / "vocab.json").write_text(json.dumps({
            "mode": "canonical_index", "genes": genes, "embedding_size": identity.embedding_size,
        }))
        config = {
            "hidden_dim": 16, "gene_dim": 8, "num_heads": 4, "transformer_layers": 1,
            "dropout": 0.0, "gene_embedding_size": identity.embedding_size,
            "axial_hidden_dim": 8, "axial_heads": 2, "role_capacity": 2,
            "axial_ffn_dropout": 0.0, "context_gene_count": 4, "gene_vocabulary": "vocab.json",
        }
        checkpoint = save_model_checkpoint(root / "model.pt", build_model(config, device="cpu"), config)
        self.predictor = WANDPredictor(checkpoint=checkpoint, device="cpu")

    def test_symbol_column_matches_original_predictions_and_export(self):
        expected, expected_scores = self.predictor.denoise_adata(
            self.source, genes=["G1", "G3"], per_role=2,
        )
        source = self.source.copy()
        source.var["symbol"] = list(source.var_names)
        source.var_names = [f"id_{i}" for i in range(source.n_vars)]
        context = source[::-1].copy()
        with patch("wand.inference.predictor.select_context_genes", wraps=select_context_genes) as select, \
                patch.object(self.predictor, "build_niche_cache", wraps=self.predictor.build_niche_cache) as cache:
            result, scores = self.predictor.denoise_adata(
                source, genes=["G1", "G3"], symbol_column="symbol", context_adata=context, per_role=2,
            )
        self.assertEqual(select.call_args.kwargs["symbol_column"], "symbol")
        self.assertEqual(cache.call_args.kwargs["symbol_column"], "symbol")
        self.assertEqual(result.var_names.tolist(), ["G1", "G3"])
        self.assertEqual(result.var.source_gene.tolist(), ["id_1", "id_3"])
        for key in scores:
            np.testing.assert_array_equal(scores[key], expected_scores[key])
        for key in result.layers:
            np.testing.assert_array_equal(result.layers[key].toarray(), expected.layers[key].toarray())
        totals = _target_gene_totals(source, ["g1|alias", "G3"], "X", symbol_column="symbol")
        np.testing.assert_array_equal(totals, np.asarray(self.source.X[:, [1, 3]].sum(axis=0)).ravel())

    def test_symbol_column_real_cli_saved_context_roundtrip(self):
        root = Path(self.directory.name)
        source = self.source.copy()
        source.var["symbol"] = list(source.var_names)
        source.var_names = [f"id_{i}" for i in range(source.n_vars)]
        source.write_h5ad(root / "symbols.h5ad")
        expected, expected_scores = self.predictor.denoise_adata(self.source, genes=["G1"], per_role=2)
        result = run_inference(
            input_path=root / "symbols.h5ad", checkpoint=root / "model.pt", genes=["G1"],
            output_dir=root / "symbol_output", symbol_column="symbol", per_role=2,
            save_context_map=root / "symbol_contexts.csv", device="cpu",
        )
        np.testing.assert_array_equal(result.layers["denoised_counts"].toarray(), expected.layers["denoised_counts"].toarray())
        with np.load(root / "symbol_output" / "scores.npz") as scores:
            for key in expected_scores:
                np.testing.assert_array_equal(scores[key], expected_scores[key])

    def test_context_and_role_arguments_must_be_paired(self):
        for kwargs in ({"contexts": {}}, {"roles": {}}, {"contexts": {"G1": ("G3",)}},
                       {"roles": {"G1": (1,)}}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "Provide contexts and roles together\\."):
                self.predictor.denoise_adata(self.source, genes=["G0"], **kwargs)
        result, _ = self.predictor.denoise_adata(self.source, genes=["G1"], contexts={}, roles={})
        np.testing.assert_array_equal(result.layers["raw_counts"].toarray(), result.layers["denoised_counts"].toarray())

    def test_zero_vocabulary_overlap_warns_and_logs(self):
        self.predictor.identity = GeneIdentityStore.canonical_index(["UNRELATED"])
        with self.assertLogs("wand.inference", level="WARNING") as logs, \
                warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.predictor.denoise_adata(self.source, genes=["G1"], contexts={}, roles={})
        messages = [str(item.message) for item in caught if "checkpoint vocabulary" in str(item.message)]
        self.assertEqual(len(messages), 1)
        for option in ("--symbol-column", "--species", "--adapt-vocabulary"):
            self.assertIn(option, messages[0])
        self.assertTrue(any("No expressed slide genes" in message for message in logs.output))

    def test_vocabulary_overlap_uses_all_expressed_context_genes(self):
        self.predictor.identity = GeneIdentityStore.canonical_index(["G3"])
        for dense in (False, True):
            source = self.source.copy()
            source.var["symbol"] = list(source.var_names)
            source.var_names = [f"id_{i}" for i in range(source.n_vars)]
            if dense:
                source.X = source.X.toarray()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.predictor.denoise_adata(
                    source, genes=["G1"], contexts={}, roles={}, symbol_column="symbol",
                )
            self.assertFalse(any("checkpoint vocabulary" in str(item.message) for item in caught))

    def test_unexpressed_vocabulary_matches_do_not_suppress_warning(self):
        self.predictor.identity = GeneIdentityStore.canonical_index(["G0"])
        with self.assertWarnsRegex(UserWarning, "No expressed slide genes"):
            self.predictor.denoise_adata(self.source, genes=["G1"], contexts={}, roles={})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.predictor.denoise_adata(self.source, genes=["G0"], contexts={}, roles={})
        self.assertFalse(any("checkpoint vocabulary" in str(item.message) for item in caught))

    def test_duplicate_canonical_symbols_warn_once_and_use_first(self):
        source = self.source.copy()
        symbols = list(source.var_names)
        symbols[3] = "g1|alias"
        source.var["symbol"] = symbols
        source.var_names = [f"id_{i}" for i in range(source.n_vars)]
        with warnings.catch_warnings(record=True) as caught, self.assertLogs("wand.inference", level="WARNING") as logs:
            warnings.simplefilter("always")
            result, _ = self.predictor.denoise_adata(
                source, genes=["G1"], contexts={}, roles={}, symbol_column="symbol",
            )
        duplicate_messages = [str(item.message) for item in caught if "duplicate canonical" in str(item.message)]
        self.assertEqual(len(duplicate_messages), 1)
        for text in ("1 duplicate", "G1", "first occurrence", "var_names_make_unique()"):
            self.assertIn(text, duplicate_messages[0])
        self.assertTrue(any("duplicate canonical" in item for item in logs.output))
        np.testing.assert_array_equal(result.layers["raw_counts"].toarray().ravel(), self.source.X[:, 1].toarray().ravel())

    def test_missing_target_errors_list_genes_and_limit_examples(self):
        missing = [f"MISSING{i}" for i in range(12)]
        for call in (
            lambda: _target_gene_totals(self.source, missing, "X"),
            lambda: build_adjusted_adata(self.source, genes=missing, niche_outputs={}),
            lambda: self.predictor.denoise_adata(self.source, genes=missing),
        ):
            with self.subTest(call=call), self.assertRaises(KeyError) as error:
                call()
            message = str(error.exception)
            self.assertIn("Missing target genes", message)
            self.assertIn("MISSING0", message)
            self.assertIn("MISSING9", message)
            self.assertNotIn("MISSING10", message)

    def test_context_spots_align_before_selection_and_cache(self):
        """Reorder context spots and ignore extras without changing predictions."""
        feature = self.source.copy()
        feature.X = feature.X * 2
        expected, expected_scores = self.predictor.denoise_adata(
            self.source, genes=["G1", "G3"], context_adata=feature, per_role=2,
        )
        extra = feature[:1].copy()
        extra.obs_names = ["extra"]
        augmented = ad.concat([feature, extra])
        for context in (feature[::-1].copy(), augmented[::-1].copy()):
            with self.subTest(extra_spots=context.n_obs > self.source.n_obs):
                original_names = context.obs_names.copy()
                with patch("wand.inference.predictor.select_context_genes", wraps=select_context_genes) as select:
                    with patch.object(self.predictor, "build_niche_cache", wraps=self.predictor.build_niche_cache) as cache:
                        result, scores = self.predictor.denoise_adata(
                            self.source, genes=["G1", "G3"], context_adata=context, per_role=2,
                        )
                self.assertTrue(select.call_args.args[0].obs_names.equals(self.source.obs_names))
                self.assertTrue(cache.call_args.kwargs["adata"].obs_names.equals(self.source.obs_names))
                self.assertTrue(context.obs_names.equals(original_names))
                self.assertTrue(result.obs_names.equals(self.source.obs_names))
                for key in scores:
                    np.testing.assert_array_equal(scores[key], expected_scores[key])
                for key in result.layers:
                    np.testing.assert_array_equal(result.layers[key].toarray(), expected.layers[key].toarray())

    def test_context_spot_alignment_rejects_missing_and_duplicate_names(self):
        """Reject ambiguous or incomplete spot matches even for all-zero targets."""
        duplicate_context = self.source.copy()
        duplicate_context.obs_names = ["s0", *self.source.obs_names[1:-1], "s0"]
        duplicate_target = self.source.copy()
        duplicate_target.obs_names = duplicate_context.obs_names
        renamed_context = self.source.copy()
        renamed_context.obs_names = ["other", *self.source.obs_names[1:]]
        cases = (
            (self.source, self.source[:-1].copy(), "missing"),
            (self.source, renamed_context, "missing"),
            (self.source, duplicate_context, "unique"),
            (duplicate_target, self.source, "unique"),
            (duplicate_target, duplicate_context, "unique"),
        )
        for source, context, message in cases:
            with self.subTest(source=source.obs_names.tolist(), context=context.obs_names.tolist()):
                with self.assertRaisesRegex(ValueError, message):
                    self.predictor.denoise_adata(source, genes=["G0"], context_adata=context)

    def test_cli_saved_context_map_uses_aligned_spots(self):
        """Select and save contexts using only target-aligned context spots."""
        root = Path(self.directory.name)
        input_path = root / "source.h5ad"
        context_path = root / "context.h5ad"
        self.source.write_h5ad(input_path)
        extra = self.source[:1].copy()
        extra.obs_names = ["extra"]
        ad.concat([self.source, extra])[::-1].copy().write_h5ad(context_path)
        expected, expected_scores = self.predictor.denoise_adata(
            self.source, genes=["G1"], per_role=2,
        )
        with patch("wand.cli.select_context_genes", wraps=select_context_genes) as select:
            result = run_inference(
                input_path=input_path, checkpoint=root / "model.pt", genes=["G1"],
                output_dir=root / "output", context_input=context_path, matrix_layer="X",
                save_context_map=root / "contexts.csv", per_role=2, device="cpu",
            )
        self.assertTrue(select.call_args.args[0].obs_names.equals(self.source.obs_names))
        contexts, roles = load_context_map(root / "contexts.csv", "source", ["G1"])
        selected_contexts, selected_roles = select_context_genes(
            self.source, ["G1"], matrix_layer="X", per_role=2,
        )
        self.assertEqual(contexts, selected_contexts)
        self.assertEqual(roles, selected_roles)
        np.testing.assert_array_equal(result.layers["denoised_counts"].toarray(), expected.layers["denoised_counts"].toarray())
        with np.load(root / "output" / "scores.npz") as saved:
            for key in expected_scores:
                np.testing.assert_array_equal(saved[key], expected_scores[key])

    def test_cli_rejects_missing_context_spots_before_selection(self):
        """Validate saved-map inputs before any context selection occurs."""
        root = Path(self.directory.name)
        input_path = root / "source.h5ad"
        context_path = root / "context.h5ad"
        self.source.write_h5ad(input_path)
        self.source[:-1].copy().write_h5ad(context_path)
        with patch("wand.cli.select_context_genes", side_effect=AssertionError("Must validate spots first")):
            with self.assertRaisesRegex(ValueError, "missing"):
                run_inference(
                    input_path=input_path, checkpoint=root / "model.pt", genes=["G1"],
                    output_dir=root / "output", context_input=context_path, matrix_layer="X",
                    save_context_map=root / "contexts.csv", per_role=2, device="cpu",
                )

    def test_matrix_validation_rejects_invalid_counts_without_densifying(self):
        for value in (-1.0, np.nan, np.inf, -np.inf):
            for make in (np.asarray, sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix, sparse.lil_matrix, sparse.dok_matrix):
                with self.subTest(value=value, matrix=make):
                    matrix = make([[0.0, value]])
                    with self.assertRaisesRegex(ValueError, "Input must contain finite, nonnegative counts"):
                        _validate_inference_matrix(matrix, label="Input")
        with patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("Must stay sparse")):
            _validate_inference_matrix(sparse.csr_matrix([[0, 2], [3, 0]]), label="Input")

    def test_sparse_duplicate_coordinates_do_not_hide_negative_values(self):
        matrix = sparse.coo_matrix(([-1.0, 2.0], ([0, 0], [0, 0])), shape=(1, 1))
        with self.assertRaisesRegex(ValueError, "Input must contain finite, nonnegative counts"):
            _validate_inference_matrix(matrix, label="Input")

    def test_fractional_warning_and_integer_float_counts(self):
        for make in (np.asarray, sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix, sparse.lil_matrix, sparse.dok_matrix):
            with self.subTest(matrix=make):
                with self.assertWarnsRegex(UserWarning, "small fractional values.*log-normalized.*observed nonnegative counts"):
                    _validate_inference_matrix(make([[0.0, 0.5, 2.25]]), label="Input")
                for values in ([[0, 1, 2]], [[0.0, 1.0, 20.0]], [[0.0, 0.0, 0.0]], [[0.5, 21.0, 1.0]]):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        _validate_inference_matrix(make(values), label="Input")
                    self.assertEqual(caught, [])

    def test_denoise_validates_target_and_context_before_fast_path(self):
        for value in (-1.0, np.nan, np.inf):
            for dense in (False, True):
                with self.subTest(value=value, dense=dense):
                    bad = self.source.copy()
                    matrix = bad.X.toarray()
                    matrix[0, 1] = value
                    bad.X = matrix if dense else sparse.csr_matrix(matrix)
                    with self.assertRaisesRegex(ValueError, "Target matrix must contain finite"):
                        self.predictor.denoise_adata(bad, genes=["G0"])
                    with self.assertRaisesRegex(ValueError, "Context matrix must contain finite"):
                        self.predictor.denoise_adata(self.source, genes=["G0"], context_adata=bad)
                    source = self.source.copy()
                    source.layers["bad"] = bad.X
                    with self.assertRaisesRegex(ValueError, "Context matrix must contain finite"):
                        self.predictor.denoise_adata(source, genes=["G0"], context_layer="bad")

    def test_cache_validates_in_memory_and_backed_input(self):
        for value in (-1.0, np.nan, np.inf):
            with self.subTest(value=value):
                bad = self.source.copy()
                bad.X.data[0] = value
                with self.assertRaisesRegex(ValueError, "Context matrix must contain finite"):
                    self.predictor.build_niche_cache(adata=bad, contexts={}, matrix_layer="X")
                path = Path(self.directory.name) / "invalid.h5ad"
                bad.write_h5ad(path)
                with self.assertRaisesRegex(ValueError, "Context matrix must contain finite"):
                    self.predictor.build_niche_cache(h5ad_path=path, contexts={}, matrix_layer="X")

    def test_denoise_warns_for_fractional_target_and_context(self):
        fractional = self.source.copy()
        fractional.X.data[:] = np.log1p(fractional.X.data)
        with self.assertWarnsRegex(UserWarning, "Target matrix contains small fractional"):
            self.predictor.denoise_adata(fractional, genes=["G0"])
        with self.assertWarnsRegex(UserWarning, "Context matrix contains small fractional"):
            self.predictor.denoise_adata(self.source, genes=["G0"], context_adata=fractional)

    def test_mixed_zero_genes_preserve_order_and_expressed_outputs(self):
        genes = ["G2", "G3", "g0", "G1"]
        expected, original = self.predictor.denoise_adata(
            self.source, genes=genes, per_role=2, batch_size=5, skip_zero_genes=False,
        )
        with patch("wand.inference.predictor.select_context_genes", wraps=select_context_genes) as select:
            with patch.object(self.predictor, "predict_gene", wraps=self.predictor.predict_gene) as predict:
                with self.assertLogs("wand.inference", level="INFO") as logs:
                    actual, scores = self.predictor.denoise_adata(self.source, genes=genes, per_role=2, batch_size=5)
        self.assertEqual(select.call_args.args[1], ["G3", "G1"])
        self.assertEqual([call.kwargs["gene"] for call in predict.call_args_list], ["G3", "G1"])
        self.assertEqual(actual.var_names.tolist(), genes)
        self.assertEqual(actual.shape, (12, 4))
        for key, values in scores.items():
            np.testing.assert_array_equal(values[:, [1, 3]], original[key][:, [1, 3]])
            np.testing.assert_array_equal(values[:, [0, 2]], np.zeros((12, 2), dtype=np.float32))
        for key in expected.layers:
            np.testing.assert_array_equal(actual.layers[key].toarray(), expected.layers[key].toarray())
        self.assertIn("Skipping 2 all-zero genes", " ".join(logs.output))
        self.assertIn("Completed inference", " ".join(logs.output))

    def test_all_zero_targets_skip_selection_cache_and_model(self):
        source = self.source.copy()
        source.layers["zeros"] = source.X * 0
        del source.obsm["spatial"]
        genes = ["G4", "G0", "G2"]
        with patch("wand.inference.predictor.select_context_genes", side_effect=AssertionError("Must skip selector")):
            with patch.object(self.predictor, "build_niche_cache", side_effect=AssertionError("Must skip cache")):
                with patch.object(self.predictor, "predict_gene", side_effect=AssertionError("Must skip model")):
                    result, scores = self.predictor.denoise_adata(source, genes=genes, matrix_layer="zeros")
        self.assertEqual(result.var_names.tolist(), genes)
        pd.testing.assert_frame_equal(result.obs, source.obs)
        self.assertEqual({key for key in result.layers if key is not None}, {
            "raw_counts", "denoised_counts", "raw_log1p", "denoised_log1p", "raw_minus_clean_counts",
        })
        for values in scores.values():
            self.assertEqual(values.shape, (12, 3))
            self.assertEqual(values.dtype, np.float32)
            np.testing.assert_array_equal(values, 0)
        path = Path(self.directory.name) / "WAND.h5ad"
        result.write_h5ad(path)
        recovered = ad.read_h5ad(path)
        self.assertEqual(recovered.var_names.tolist(), genes)
        self.assertEqual(recovered.layers["denoised_counts"].nnz, 0)

    def test_zero_gene_opt_out_runs_normal_pipeline(self):
        with patch("wand.inference.predictor.select_context_genes", wraps=select_context_genes) as select:
            with patch.object(self.predictor, "build_niche_cache", wraps=self.predictor.build_niche_cache) as cache:
                with patch.object(self.predictor, "predict_gene", wraps=self.predictor.predict_gene) as predict:
                    result, _ = self.predictor.denoise_adata(self.source, genes=["G0", "G2"], per_role=2, skip_zero_genes=False)
        self.assertEqual(select.call_args.args[1], ["G0", "G2"])
        self.assertEqual(cache.call_count, 1)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(result.layers["denoised_counts"].nnz, 0)

    def test_raw_totals_and_progress_for_ten_expressed_genes(self):
        source = self.source.copy()
        source.layers["zeros"] = source.X * 0
        genes = self.source.var_names.tolist()
        np.testing.assert_array_equal(_target_gene_totals(source, genes[::-1], "X"), np.asarray(source.X.sum(axis=0)).ravel()[::-1])
        np.testing.assert_array_equal(_target_gene_totals(source, genes, "zeros"), np.zeros(12))
        with self.assertLogs("wand.inference", level="INFO") as logs:
            self.predictor.denoise_adata(source, genes=genes, per_role=2)
        self.assertIn("Inference progress: 10/10 expressed genes", " ".join(logs.output))

    def test_empty_or_invalid_context_returns_neutral_passthrough_without_attenuation(self):
        contexts = {
            "G1": (),
            "G3": ("MISSING_GENE",),
            "G4": ("G4",),
            "G5": ("G0",),  # G0 is all-zero and omitted from the niche cache
        }
        roles = {
            "G1": (),
            "G3": (1,),
            "G4": (1,),
            "G5": (2,),
        }
        with patch.object(self.predictor.model, "forward", side_effect=AssertionError("Must skip model forward")):
            with self.assertLogs("wand.inference", level="WARNING") as logs:
                adjusted, scores = self.predictor.denoise_adata(
                    self.source,
                    genes=["G1", "G3", "G4", "G5"],
                    contexts=contexts,
                    roles=roles,
                    batch_size=4,
                )
        raw = adjusted.layers["raw_counts"].toarray()
        denoised = adjusted.layers["denoised_counts"].toarray()
        np.testing.assert_allclose(denoised, raw, rtol=1e-6, atol=1e-6)
        for key, expected in (
            ("C_exist", 1.0),
            ("C_local", 1.0),
            ("C_meso", 1.0),
            ("P_hard_negative", 0.0),
            ("P_negative", 0.0),
            ("uncertainty", 1.0),
        ):
            np.testing.assert_array_equal(scores[key], np.full((12, 4), expected, dtype=np.float32))
        self.assertIn("4 expressed genes with no valid context genes", " ".join(logs.output))

        cache = self.predictor.build_niche_cache(adata=self.source, contexts={}, matrix_layer="X")
        empty_spots = self.predictor.predict_gene(
            cache=cache, gene="G1", context_genes=(), context_roles=(), spots=[]
        )
        for values in empty_spots.values():
            self.assertEqual(values.shape, (0,))
            self.assertEqual(values.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
