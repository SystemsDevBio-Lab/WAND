from dataclasses import replace
import unittest
from unittest import mock
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from wand.config import ContextConfig, SupervisionConfig, TrainConfig
from wand.train import dataset, trainer


def _slide():
    counts = np.array([[8, 2, 1], [6, 3, 2], [1, 8, 3], [2, 7, 1]], dtype=np.float32)
    result = ad.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame({"fine": ["a", "a", "b", "b"], "coarse": ["x", "y", "x", "y"]}, index=["s0", "s1", "s2", "s3"]),
        var=pd.DataFrame({"symbol": ["A", "B", "C"]}, index=["id0", "id1", "id2"]),
    )
    result.obsm["spatial"] = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    return result


class SupervisionConfigOptionsTests(unittest.TestCase):
    def test_legacy_defaults_and_roundtrip(self):
        config = SupervisionConfig.from_dict({})
        self.assertEqual(config.domain_method, "multiscale_kmeans")
        self.assertEqual(config.k_values, (6, 8, 10, 12, 15, 18))
        self.assertIsNone(config.domain_resolutions)
        self.assertEqual(config.banksy_lambda, 0.8)
        self.assertEqual(SupervisionConfig.from_dict(config.to_dict()), config)

    def test_single_and_multiple_domain_counts(self):
        for value, expected in [(8, (8,)), ([6, 8], (6, 8)), ((2,), (2,)), (np.int64(4), (4,))]:
            with self.subTest(value=value):
                self.assertEqual(SupervisionConfig.from_dict({"k_values": value}).k_values, expected)
        for value in (True, False, [True], [2.5], "8", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SupervisionConfig.from_dict({"k_values": value})

    def test_single_and_multiple_resolutions(self):
        for value, expected in [(None, None), (1, (1.0,)), (0.6, (0.6,)), ([0.3, 0.6], (0.3, 0.6))]:
            with self.subTest(value=value):
                self.assertEqual(SupervisionConfig.from_dict({"domain_resolutions": value}).domain_resolutions, expected)
        for value in (True, False, [False], "0.6", ["0.6"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                SupervisionConfig.from_dict({"domain_resolutions": value})

    def test_domain_option_validation(self):
        context = ContextConfig()
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"):
            dataset._validate_supervision_options(context, SupervisionConfig(domain_method=method))
        for lam in (0, 1, 0.8):
            dataset._validate_supervision_options(context, SupervisionConfig(banksy_lambda=lam))
        for changes in (
            {"domain_method": "unknown"},
            *({"banksy_lambda": value} for value in (-0.1, 1.1, np.nan, np.inf, None)),
            {"k_values": ()}, {"k_values": (0,)}, {"k_values": (-1,)},
            {"k_values": (True,)}, {"k_values": (1.2,)},
            {"domain_resolutions": (0.5,)},
            *({"domain_method": "spatial_leiden", "domain_resolutions": value}
              for value in ((), (0,), (-1,), (np.nan,), (np.inf,), (True,), True)),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dataset._validate_supervision_options(context, SupervisionConfig(**changes))

    def test_empty_counts_allowed_only_for_resolutions_or_external_domains(self):
        context = ContextConfig()
        empty = SupervisionConfig(k_values=())
        dataset._validate_supervision_options(context, empty, domain_column="fine")
        dataset._validate_supervision_options(context, empty, labels_by_k={2: np.array([0, 1])})
        dataset._validate_supervision_options(
            context, replace(empty, domain_method="spatial_leiden", domain_resolutions=(0.5,)),
        )
        with self.assertRaisesRegex(ValueError, "Provide either domain_column or labels_by_k, not both"):
            dataset._validate_supervision_options(context, empty, domain_column="fine", labels_by_k={})


class DomainColumnOptionsTests(unittest.TestCase):
    def setUp(self):
        self.slide = _slide()
        self.context = ContextConfig(context_gene_count=2, per_role=1, ring_ks=(1, 2, 2, 3))
        self.supervision = SupervisionConfig(k_values=())

    def resolve(self, columns, labels_by_k=None):
        return dataset._resolve_domain_partitions(
            self.slide, self.slide.X, self.slide.obsm["spatial"],
            domain_column=columns, labels_by_k=labels_by_k, context=self.context,
            supervision=self.supervision, random_state=7,
        )

    def prepare(self, **kwargs):
        options = dict(
            genes=["A"], symbol_column="symbol", domain_column="fine",
            contexts={"A": ["B"]}, roles={"A": [1]},
            context_config=self.context, supervision_config=self.supervision,
        )
        options.update(kwargs)
        with mock.patch.object(dataset, "_prepare_target_labels", return_value={}):
            return dataset.prepare_slide_supervision(self.slide, **options)

    def test_single_string_and_single_column_list_keep_partition_key(self):
        single, valid = self.resolve("fine")
        sequence, other_valid = self.resolve(["fine"])
        self.assertEqual(list(single), [2])
        np.testing.assert_array_equal(single[2], sequence[2])
        np.testing.assert_array_equal(valid, np.ones(4, dtype=bool))
        np.testing.assert_array_equal(valid, other_valid)

    def test_multiple_columns_with_equal_cardinality_do_not_overwrite(self):
        partitions, valid = self.resolve(["fine", "coarse"])
        self.assertEqual(list(partitions), [2, 3])
        np.testing.assert_array_equal(partitions[2], ["a", "a", "b", "b"])
        np.testing.assert_array_equal(partitions[3], ["x", "y", "x", "y"])
        self.assertTrue(valid.all())
        prepared = self.prepare(domain_column=["fine", "coarse"])
        self.assertEqual(list(prepared.labels_by_k), [2, 3])

    def test_combined_missing_and_whitespace_validity(self):
        self.slide.obs["fine"] = [" a ", None, "b", "b"]
        self.slide.obs["coarse"] = [" x ", "y", "y", " "]
        partitions, valid = self.resolve(["fine", "coarse"])
        np.testing.assert_array_equal(valid, [True, False, True, False])
        np.testing.assert_array_equal(partitions[2], ["a", "__unassigned__", "b", "__unassigned__"])
        np.testing.assert_array_equal(partitions[3], ["x", "__unassigned__", "y", "__unassigned__"])

    def test_single_domain_and_all_missing_columns_fail_immediately(self):
        for values, expected in [(["a"] * 4, 1), ([None] * 4, 0), ([" "] * 4, 0)]:
            self.slide.obs["fine"] = values
            with self.subTest(values=values), mock.patch.object(dataset, "build_niche_cache") as build:
                with self.assertRaisesRegex(ValueError, f"Domain column 'fine' must contain at least two non-missing domains \\(found {expected}\\)"):
                    self.prepare()
                build.assert_not_called()

    def test_each_column_must_have_multiple_domains_in_shared_valid_subset(self):
        self.slide.obs["fine"] = ["a", "a", "b", "b"]
        self.slide.obs["coarse"] = ["x", "y", None, " "]
        with self.assertRaisesRegex(ValueError, "Domain column 'fine'.*found 1"):
            self.resolve(["fine", "coarse"])
        self.slide.obs["fine"] = ["a", "b", "a", "b"]
        self.slide.obs["coarse"] = ["x"] * 4
        with self.assertRaisesRegex(ValueError, "Domain column 'coarse'.*found 1"):
            self.resolve(["fine", "coarse"])

    def test_missing_columns_list_missing_and_available_names(self):
        with self.assertRaises(KeyError) as error:
            self.resolve(["missing_one", "missing_two"])
        for name in ("missing_one", "missing_two", "fine", "coarse", "adata.obs"):
            self.assertIn(name, str(error.exception))
        for columns in ([], [1]):
            with self.subTest(columns=columns), self.assertRaises(ValueError):
                self.resolve(columns)

    def test_external_domain_inputs_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "Provide either domain_column or labels_by_k, not both"):
            self.resolve("fine", {2: np.arange(4)})
        with self.assertRaisesRegex(ValueError, "Provide either domain_column or labels_by_k, not both"):
            self.prepare(labels_by_k={2: np.arange(4)})

    def test_automatic_domain_options_are_forwarded(self):
        for method in ("multiscale_kmeans", "banksy_kmeans", "spatial_ward", "spatial_leiden"):
            config = SupervisionConfig(domain_method=method, k_values=(2,), banksy_lambda=0.3)
            if method == "spatial_leiden":
                config = replace(config, domain_resolutions=(0.4, 0.8), k_values=())
            with self.subTest(method=method), mock.patch.object(dataset, "build_multi_k_domains", return_value={2: np.array([0, 0, 1, 1])}) as build:
                dataset._resolve_domain_partitions(
                    self.slide, self.slide.X, self.slide.obsm["spatial"],
                    domain_column=None, labels_by_k=None, context=self.context,
                    supervision=config, random_state=7,
                )
                self.assertEqual(build.call_args.kwargs, dict(
                    k_values=config.k_values, ring_ks=self.context.ring_ks, random_state=7,
                    method=method, resolutions=config.domain_resolutions, banksy_lambda=0.3,
                ))

    def test_missing_explicit_genes_are_logged_and_existing_targets_retained(self):
        with self.assertLogs("wand.train", level="WARNING") as log:
            targets, mapping = dataset._resolve_target_genes(
                self.slide, ["A", "B", "C"], ["A", "ABSENT"],
                max_genes=3, matrix_layer="X", symbol_column="symbol",
            )
        self.assertEqual(targets, ("A",))
        self.assertEqual(mapping["A"], 0)
        self.assertIn("ABSENT", log.output[0])

    def test_duplicate_canonical_names_warn_once_and_use_first_occurrence(self):
        self.slide.var["symbol"] = ["A", "a", "C"]
        with warnings.catch_warnings(record=True) as caught, self.assertLogs("wand.train", level="WARNING") as log:
            warnings.simplefilter("always")
            self.prepare(contexts={"A": ["C"]})
        duplicate = [warning for warning in caught if "duplicate canonical gene names" in str(warning.message)]
        self.assertEqual(len(duplicate), 1)
        self.assertIn("1 duplicate", str(duplicate[0].message))
        self.assertIn("first occurrence", str(duplicate[0].message))
        self.assertIn("var_names_make_unique()", str(duplicate[0].message))
        self.assertIn("duplicate canonical", log.output[0])
        _, mapping = dataset._resolve_target_genes(
            self.slide, ["A", "a", "C"], ["a"], max_genes=3,
            matrix_layer="X", symbol_column="symbol",
        )
        self.assertEqual(mapping["A"], 0)

    def test_training_coordinates_reject_nonfinite_and_zero_width(self):
        for coords in (np.full((4, 2), np.nan), np.empty((4, 0))):
            self.slide.obsm["spatial"] = coords
            with self.subTest(shape=coords.shape), self.assertRaises(ValueError):
                self.prepare()

    def test_count_validation_rejects_stored_negative_duplicate_before_csr(self):
        observed = sparse.coo_matrix(([-1.0, 2.0], ([0, 0], [0, 0])), shape=(4, 3))
        with mock.patch.object(dataset, "matrix_from_layer", return_value=observed):
            with self.assertRaisesRegex(ValueError, "Training matrix must contain finite, nonnegative counts"):
                dataset._count_matrix(self.slide, "X")

    def test_count_validation_checks_after_conversion_and_warns_only_once(self):
        observed = np.full((4, 3), 0.5)
        with mock.patch.object(dataset, "matrix_from_layer", return_value=observed):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                matrix = dataset._count_matrix(self.slide, "X")
        self.assertEqual(len(caught), 1)
        self.assertTrue(sparse.isspmatrix_csr(matrix))
        overflow = sparse.coo_matrix(([1.0e308, 1.0e308], ([0, 0], [0, 0])), shape=(4, 3))
        with mock.patch.object(dataset, "matrix_from_layer", return_value=overflow), np.errstate(over="ignore"):
            with self.assertRaisesRegex(ValueError, "finite, nonnegative counts"):
                dataset._count_matrix(self.slide, "X")

    def test_train_api_forwards_multiple_domain_columns_and_symbol_column(self):
        context = self.context
        initialization = (mock.Mock(), mock.Mock(), context, [], "{}", {}, {})
        with mock.patch.object(trainer, "_initialize_model_and_vocabulary", return_value=initialization):
            with mock.patch.object(trainer, "_prepare_training_loader", return_value=(mock.Mock(), ["A"])) as prepare:
                with mock.patch.object(trainer, "fit_batches", return_value=[]):
                    with mock.patch.object(trainer, "_save_training_bundle", return_value={"ok": True}):
                        result = trainer.train_from_anndata(
                            [self.slide], "unused", genes=["A"], symbol_column="symbol",
                            domain_column=["fine", "coarse"],
                            train_config=TrainConfig(device="cpu", use_amp=False, threads=2),
                        )
        self.assertEqual(result, {"ok": True})
        self.assertEqual(prepare.call_args.args[4], "symbol")
        self.assertEqual(prepare.call_args.args[5], ["fine", "coarse"])


if __name__ == "__main__":
    unittest.main()
