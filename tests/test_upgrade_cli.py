import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd

from wand.cli import _target_genes, evaluate_main, infer_main, run_inference, train_main


class UpgradeCLITests(unittest.TestCase):
    def setUp(self):
        self.source = ad.AnnData(
            np.array([[2, 3], [4, 5]], dtype=np.float32),
            var=pd.DataFrame({"symbol": ["A", "B"]}, index=["id_a", "id_b"]),
        )
        self.source.obsm["spatial"] = np.array([[0, 0], [1, 0]])
        self.summary = dict(checkpoint="model.pt", vocabulary="vocab.json", n_samples=2, trained_genes=["A"])
        self.train_args = ["--input", "slide.h5ad", "--output-dir", "output"]
        self.eval_args = ["--raw", "raw.h5ad", "--estimate", "estimate.h5ad",
                          "--reference", "reference.h5ad", "--output-dir", "output"]

    def train(self, flags):
        with patch("wand.cli.ad.read_h5ad", return_value=self.source), \
                patch("wand.cli.train_from_anndata", return_value=self.summary) as train, \
                contextlib.redirect_stdout(io.StringIO()):
            train_main(self.train_args + flags)
        return train.call_args.kwargs

    def test_train_domain_methods_and_single_multi_k(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"):
            for token, expected in (("8", (8,)), ("6,8,10", (6, 8, 10))):
                with self.subTest(method=method, token=token):
                    kwargs = self.train(["--domain-method", method, "--domain-k", token])
                    config = kwargs["supervision_config"]
                    self.assertEqual(config.domain_method, method)
                    self.assertEqual(config.k_values, expected)
        config = self.train(["--domain-method", "banksy_kmeans", "--banksy-lambda", "0.4"])["supervision_config"]
        self.assertEqual(config.banksy_lambda, 0.4)

    def test_train_external_columns_and_symbol_column(self):
        for tokens, expected in ((["coarse"], "coarse"), (["coarse,fine", "other"], ["coarse", "fine", "other"]),
                                 (["coarse", "fine"], ["coarse", "fine"])):
            with self.subTest(tokens=tokens):
                kwargs = self.train(["--domain-column", *tokens, "--symbol-column", "symbol"])
                self.assertEqual(kwargs["domain_column"], expected)
                self.assertEqual(kwargs["symbol_column"], "symbol")

    def test_train_resolutions_and_config_overrides(self):
        for token, expected in (("0.6", (0.6,)), ("0.3,0.6,1", (0.3, 0.6, 1.0))):
            config = self.train(["--domain-method", "spatial_leiden", "--domain-resolution", token])["supervision_config"]
            self.assertEqual(config.domain_resolutions, expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"supervision": {"domain_method": "spatial_leiden", "k_values": 4}}))
            config = self.train(["--config", str(path), "--domain-resolution", "0.4"])["supervision_config"]
            self.assertEqual(config.domain_resolutions, (0.4,))
            self.assertEqual(config.k_values, (4,))

    def test_train_bad_flags_fail_before_loading_slides(self):
        cases = [
            ["--domain-column", "a", "--domain-method", "spatial_ward"],
            ["--domain-column", "a", "--domain-k", "8"],
            ["--domain-column", "a", "--domain-resolution", "0.4"],
            ["--domain-column", "a", "--banksy-lambda", "0.4"],
            ["--domain-method", "spatial_leiden", "--domain-k", "8", "--domain-resolution", "0.4"],
            ["--domain-resolution", "0.4"], ["--banksy-lambda", "0.4"],
            ["--domain-column", ","],
        ]
        cases += [["--domain-k", value] for value in ("0", "-1", "2.5", "", "2,", "2,-1")]
        cases += [["--domain-method", "spatial_leiden", "--domain-resolution", value]
                  for value in ("0", "-0.1", "nan", "inf", "", "0.5,")]
        cases += [["--domain-method", "banksy_kmeans", "--banksy-lambda", value]
                  for value in ("-0.1", "1.1", "nan", "inf")]
        for flags in cases:
            with self.subTest(flags=flags), patch("wand.cli.ad.read_h5ad") as read, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                train_main(self.train_args + flags)
            self.assertEqual(error.exception.code, 2)
            read.assert_not_called()

    def test_infer_symbol_column_and_all_gene_selection(self):
        self.assertEqual(_target_genes(self.source, None, None, True, symbol_column="symbol"), ["A", "B"])
        with patch("wand.cli.run_inference") as infer:
            infer_main(["--input", "slide.h5ad", "--checkpoint", "model.pt", "--all-genes",
                        "--symbol-column", "symbol", "--output-dir", "output"])
        self.assertEqual(infer.call_args.kwargs["symbol_column"], "symbol")

    def test_run_inference_forwards_symbols_to_saved_context_and_prediction(self):
        scores = {name: np.ones((2, 2), dtype=np.float32) for name in (
            "C_exist", "C_local", "C_meso", "P_hard_negative", "P_negative", "uncertainty",
        )}
        with tempfile.TemporaryDirectory() as directory, \
                patch("wand.cli.WANDPredictor") as predictor, \
                patch("wand.cli.ad.read_h5ad", return_value=self.source), \
                patch("wand.cli.select_context_genes", return_value=({"A": (), "B": ()}, {"A": (), "B": ()})) as select:
            predictor.return_value.denoise_adata.return_value = (self.source.copy(), scores)
            run_inference(input_path="slide.h5ad", checkpoint="model.pt", output_dir=directory,
                          all_genes=True, symbol_column="symbol", save_context_map=Path(directory) / "contexts.csv")
            self.assertEqual(select.call_args.kwargs["symbol_column"], "symbol")
            kwargs = predictor.return_value.denoise_adata.call_args.kwargs
            self.assertEqual(kwargs["symbol_column"], "symbol")
            self.assertEqual(kwargs["genes"], ["A", "B"])

    def test_evaluate_defaults_and_custom_flags(self):
        with patch("wand.cli.evaluate_registered") as evaluate:
            evaluate_main(self.eval_args + ["--genes", "A,B"])
        kwargs = evaluate.call_args.kwargs
        self.assertEqual(kwargs["estimate_layer"], "denoised_counts")
        self.assertEqual(kwargs["reference_layer"], "mean_count_per_cell")
        self.assertEqual(kwargs["valid_column"], "reference_valid")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "genes.txt"
            path.write_text("# panel\nA\n\n B \n")
            with patch("wand.cli.evaluate_registered") as evaluate:
                evaluate_main(self.eval_args + ["--genes-file", str(path), "--estimate-layer", "clean",
                                               "--reference-layer", "truth", "--valid-column", "usable"])
            kwargs = evaluate.call_args.kwargs
            self.assertEqual(kwargs["genes"], ["A", "B"])
            self.assertEqual(kwargs["estimate_layer"], "clean")
            self.assertEqual(kwargs["reference_layer"], "truth")
            self.assertEqual(kwargs["valid_column"], "usable")

    def test_evaluate_validity_disabled_and_gene_source_exclusion(self):
        for flags in (["--no-valid-column"], ["--valid-column", ""],
                      ["--valid-column", "usable", "--no-valid-column"]):
            with patch("wand.cli.evaluate_registered") as evaluate:
                evaluate_main(self.eval_args + ["--genes", "A", *flags])
            self.assertIsNone(evaluate.call_args.kwargs["valid_column"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate_main(self.eval_args + ["--genes", "A", "--genes-file", "genes.txt"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate_main(self.eval_args + ["--genes", " , "])


if __name__ == "__main__":
    unittest.main()
