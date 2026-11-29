"""Input validation and robust spatial context selection."""

from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from wand.data.io import (
    coordinates,
    gene_names,
    matrix_from_layer,
    validate_coordinates,
    validate_count_matrix,
)
from wand.data.niche import build_niche_cache
from wand.data.selector import _in_tissue_mask, _row_normalized_knn, select_context_genes


class CountValidationTests(unittest.TestCase):
    def test_valid_dense_and_all_sparse_formats_stay_sparse(self):
        values = np.array([[0.0, 2.0], [3.0, 0.0]])
        validate_count_matrix(values, label="Counts")
        for format_name in ("csr", "csc", "coo", "bsr", "dia", "lil", "dok"):
            matrix = sparse.csr_matrix(values).asformat(format_name)
            with self.subTest(format=format_name), mock.patch.object(
                type(matrix), "toarray", side_effect=AssertionError("Unexpected densification")
            ):
                validate_count_matrix(matrix, label="Counts")

    def test_negative_and_nonfinite_counts_raise_for_every_format(self):
        for invalid in (-1.0, np.nan, np.inf, -np.inf):
            values = np.array([[0.0, invalid], [3.0, 0.0]])
            matrices = [values] + [
                sparse.csr_matrix(values).asformat(format_name)
                for format_name in ("csr", "csc", "coo", "bsr", "dia", "lil", "dok")
            ]
            for matrix in matrices:
                with self.subTest(value=invalid, format=getattr(matrix, "format", "dense")):
                    with self.assertRaisesRegex(
                        ValueError, "Counts must contain finite, nonnegative counts"
                    ):
                        validate_count_matrix(matrix, label="Counts")

    def test_duplicate_entries_cannot_hide_negative_counts(self):
        coo = sparse.coo_matrix(([-2.0, 4.0], ([0, 0], [0, 0])), shape=(1, 1))
        csr = sparse.csr_matrix(([-2.0, 4.0], [0, 0], [0, 2]), shape=(1, 1))
        self.assertEqual(coo.tocsr()[0, 0], 2.0)
        for matrix in (coo, csr):
            with self.subTest(format=matrix.format):
                with self.assertRaisesRegex(ValueError, "finite, nonnegative counts"):
                    validate_count_matrix(matrix, label="Counts")
                np.testing.assert_array_equal(matrix.data, [-2.0, 4.0])

    def test_fractional_warning_has_exact_message(self):
        message = (
            "Counts contains small fractional values and may already be log-normalized; "
            "WAND expects observed nonnegative counts."
        )
        values = np.array([[0.0, 0.25], [20.0, 1.0]])
        for matrix in (values, sparse.coo_matrix(values), sparse.lil_matrix(values)):
            with self.subTest(format=getattr(matrix, "format", "dense")):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    validate_count_matrix(matrix, label="Counts")
                self.assertEqual(len(caught), 1)
                self.assertIs(caught[0].category, UserWarning)
                self.assertEqual(str(caught[0].message), message)

    def test_integer_empty_and_large_fractional_counts_do_not_warn(self):
        for values in (
            np.array([[0, 1], [2, 20]], dtype=np.int64),
            np.array([[0.0, 1.00001]]),
            np.array([[20.1, 0.2]]),
            np.zeros((0, 2)),
            sparse.csr_matrix((2, 2)),
        ):
            with self.subTest(values=type(values).__name__):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    validate_count_matrix(values, label="Counts")
                self.assertEqual(caught, [])


class CoordinateValidationTests(unittest.TestCase):
    def test_valid_coordinates_accept_one_dimension_and_empty_slides(self):
        for values in ([[0], [1]], np.zeros((0, 2)), [[0, 1, 2], [1, 2, 3]]):
            actual = validate_coordinates(values, n_obs=len(values))
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.shape[0], len(values))

    def test_bad_shapes_and_non_numeric_coordinates_raise(self):
        for values in (1, [0, 1], np.zeros((2, 0)), np.zeros((2, 1, 1)), [["bad"]], [[0], [1, 2]]):
            with self.subTest(values=str(values)):
                with self.assertRaisesRegex(ValueError, "Spatial coordinates.*two-dimensional"):
                    validate_coordinates(values)

    def test_wrong_length_and_nonfinite_coordinates_raise(self):
        with self.assertRaisesRegex(ValueError, "expected 3, found 2"):
            validate_coordinates([[0], [1]], n_obs=3)
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite values"):
                    validate_coordinates([[value]], label="Sample coordinates")

    def test_niche_cache_validates_coordinates_before_building(self):
        counts = np.ones((3, 2), dtype=np.float32)
        for coords in (np.zeros((2, 2)), np.zeros(3), np.full((3, 2), np.nan), np.zeros((3, 0))):
            with self.subTest(shape=coords.shape):
                with self.assertRaisesRegex(ValueError, "Spatial coordinates"):
                    build_niche_cache(counts, ["A", "B"], coords)

    def test_selector_validates_all_coordinates_before_tissue_filter(self):
        adata = TissueMaskTests.make_slide()
        adata.obs["in_tissue"] = [True] * 7 + [False]
        adata.obsm["spatial"][-1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Spatial coordinates.*finite"):
            select_context_genes(adata, ["TARGET"])
        fake = SimpleNamespace(
            X=adata.X,
            var_names=adata.var_names,
            var=adata.var,
            obsm={"spatial": np.zeros((7, 2))},
        )
        with self.assertRaisesRegex(ValueError, "expected 8, found 7"):
            select_context_genes(fake, ["TARGET"])


class FriendlyInputErrorsTests(unittest.TestCase):
    def setUp(self):
        self.adata = ad.AnnData(np.ones((2, 2), dtype=np.float32))
        self.adata.layers["counts"] = self.adata.X.copy()
        self.adata.var["symbol"] = ["A", "B"]
        self.adata.obsm["embedding"] = np.zeros((2, 2))

    def test_missing_layer_lists_available_layers(self):
        with self.assertRaisesRegex(KeyError, "missing.*adata.layers.*counts"):
            matrix_from_layer(self.adata, "missing")
        self.assertIs(matrix_from_layer(self.adata, "X"), self.adata.X)
        self.assertIs(matrix_from_layer(self.adata, None), self.adata.X)

    def test_missing_symbol_column_lists_available_columns(self):
        with self.assertRaisesRegex(KeyError, "missing.*adata.var.*symbol"):
            gene_names(self.adata, symbol_column="missing")

    def test_missing_spatial_coordinates_lists_available_keys(self):
        with self.assertRaisesRegex(KeyError, r"adata.obsm\['spatial'\].*embedding"):
            coordinates(self.adata)


class TissueMaskTests(unittest.TestCase):
    @staticmethod
    def make_slide():
        values = np.array([
            [12, 10, 1], [10, 12, 1], [9, 11, 2], [8, 10, 1],
            [1, 2, 11], [2, 1, 10], [1, 1, 9], [2, 2, 12],
        ], dtype=np.float32)
        adata = ad.AnnData(values)
        adata.var_names = ["TARGET", "SUPPORT", "CONTRAST"]
        adata.obsm["spatial"] = np.column_stack((np.arange(8), np.zeros(8))).astype(np.float32)
        return adata

    def test_boolean_and_nullable_boolean_masks(self):
        for values in (
            pd.Series([True, False]),
            pd.Series([True, pd.NA], dtype="boolean"),
            pd.Series(pd.Categorical([True, None])),
        ):
            np.testing.assert_array_equal(_in_tissue_mask(values), [True, False])

    def test_numeric_and_nullable_numeric_masks_treat_nan_as_false(self):
        for values in (
            pd.Series([1.0, 0.0, np.nan, -1.0, 2.0]),
            pd.Series([1, 0, pd.NA, -1, 2], dtype="Int64"),
        ):
            np.testing.assert_array_equal(_in_tissue_mask(values), [True, False, False, False, True])

    def test_all_documented_string_values_and_categorical_masks(self):
        true_values = ["1", "1.0", "true", "t", "yes", "y", "in", "in_tissue"]
        false_values = ["0", "0.0", "false", "f", "no", "n", "out", "out_of_tissue", "", "nan", "none", "<na>"]
        values = [f" {value.upper()} " for value in true_values + false_values] + [None, pd.NA, np.nan]
        expected = [True] * len(true_values) + [False] * (len(false_values) + 3)
        for series in (pd.Series(values), pd.Series(pd.Categorical(values))):
            np.testing.assert_array_equal(_in_tissue_mask(series), expected)

    def test_unknown_values_warn_and_skip_filter(self):
        with self.assertWarnsRegex(UserWarning, "Unrecognized.*unexpected.*skipping"):
            self.assertIsNone(_in_tissue_mask(pd.Series(["true", "unexpected"])))

    def test_selector_applies_parsed_masks(self):
        cases = (
            ([True, False, True, False, True, False, True, False], [0, 2, 4, 6]),
            ([1, 0, np.nan, 1, 1, 0, 0, 1], [0, 3, 4, 7]),
            (pd.Categorical(["yes", "no", "in", "out", "true", "false", "1", "0"]), [0, 2, 4, 6]),
        )
        for values, expected in cases:
            with self.subTest(values=str(values)):
                adata = self.make_slide()
                adata.obs["in_tissue"] = values
                with mock.patch("wand.data.selector._row_normalized_knn", wraps=_row_normalized_knn) as weights:
                    select_context_genes(adata, ["TARGET"], neighbors=2)
                np.testing.assert_array_equal(weights.call_args.args[0], adata.obsm["spatial"][expected])

    def test_selector_unknown_values_matches_unfiltered_selection(self):
        adata = self.make_slide()
        expected = select_context_genes(adata, ["TARGET"], neighbors=2)
        adata.obs["in_tissue"] = ["false"] * 7 + ["unknown"]
        with self.assertWarnsRegex(UserWarning, "skipping the in_tissue filter"):
            actual = select_context_genes(adata, ["TARGET"], neighbors=2)
        self.assertEqual(actual, expected)

    def test_selector_all_false_or_missing_masks_return_empty_contexts_without_warnings(self):
        for values in ([False] * 8, [0] * 8, [np.nan] * 8, ["false"] * 8):
            with self.subTest(values=str(values)):
                adata = self.make_slide()
                adata.obs["in_tissue"] = values
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    actual = select_context_genes(adata, ["TARGET"])
                self.assertEqual(actual, ({"TARGET": ()}, {"TARGET": ()}))
                self.assertEqual(caught, [])


if __name__ == "__main__":
    unittest.main()
