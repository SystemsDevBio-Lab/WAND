import contextlib
import io
import itertools
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from wand import ContextConfig, LossConfig, ModelConfig, SupervisionConfig, TrainConfig, WANDPredictor
from wand.cli import infer_main, train_main
from wand.data import GeneIdentityStore, select_context_genes
from wand.data.geometry import deterministic_knn_indices
from wand.model import build_model, load_model_checkpoint, save_model_checkpoint
from wand.train import (
    SlidePermutationContext,
    SupervisionBatchLoader,
    build_multi_k_domains,
    build_slide_permutation_context,
    build_spatial_edges,
    compute_local_ring_evidence,
    compute_primary_source_evidence,
    fit_batches,
    iter_supervision_batches,
    prepare_slide_supervision,
    sample_epoch_context,
    select_training_genes,
    train_from_anndata,
)
from wand.train import dataset as training_dataset


def _slide(seed=41, dense=False):
    rng = np.random.default_rng(seed)
    coords = np.stack(np.meshgrid(np.arange(8), np.arange(8)), axis=-1).reshape(-1, 2)
    left = coords[:, 0] < 4
    counts = rng.poisson(2, (len(coords), 12)).astype(np.float32)
    counts[:, 0] = left * rng.integers(35, 45, len(coords))
    counts[:, 1] = ~left * rng.integers(35, 45, len(coords))
    counts[:, 2] = left * rng.integers(6, 12, len(coords))
    counts[:, 3] = ~left * rng.integers(6, 12, len(coords))
    counts[:, -2] = 10
    counts[:, -1] = 0
    source = ad.AnnData(
        counts if dense else sparse.csr_matrix(counts),
        obs=pd.DataFrame({"domain": np.where(left, "left", "right")}, index=[f"s{i}" for i in range(len(coords))]),
        var=pd.DataFrame(index=[f"G{i}" for i in range(counts.shape[1])]),
    )
    source.obsm["spatial"] = coords.astype(np.float32)
    source.layers["counts"] = source.X * 2
    return source


def _context():
    return ContextConfig(context_gene_count=4, per_role=2, neighbors=4, ring_ks=(2, 4, 8, 12))


def _supervision():
    return SupervisionConfig(k_values=(2, 3), min_domain_spots=4, block_size=8, n_permutations=49, n_bootstrap=49)


def _model():
    return ModelConfig(
        hidden_dim=16, gene_dim=8, num_heads=2, transformer_layers=1,
        axial_hidden_dim=8, axial_heads=2, role_capacity=2,
        dropout=0, axial_ffn_dropout=0,
    )


def setUpModule():
    torch.set_num_threads(2)


class EpochContextTests(unittest.TestCase):
    def test_ranked_prefixes_and_independent_reproducible_epoch_samples(self):
        correlation = tuple(f"C{i:02d}" for i in range(64))
        contrast = tuple(f"D{i:02d}" for i in range(64))
        genes = tuple(itertools.chain.from_iterable(zip(correlation, contrast)))
        roles = (1, 2) * 64
        options = dict(per_role=32, stable_per_role=16, epoch=0, seed=19)
        first = sample_epoch_context("slide", "target", genes, roles, **options)
        self.assertEqual(first, sample_epoch_context("slide", "target", genes, roles, **options))
        second = sample_epoch_context("slide", "target", genes, roles, **{**options, "epoch": 1})
        self.assertEqual(first[1], (1,) * 32 + (2,) * 32)
        for start, ranked, role in ((0, correlation, 1), (32, contrast, 2)):
            selected = first[0][start:start + 32]
            self.assertEqual(selected[:16], ranked[:16])
            self.assertEqual(len(set(selected)), 32)
            self.assertTrue(set(selected[16:]).issubset(ranked[16:]))
            self.assertTrue(set(selected[16:]) & set(ranked[32:]))
            self.assertNotEqual(set(selected[16:]), set(second[0][start + 16:start + 32]))
            single = sample_epoch_context("slide", "target", ranked, (role,) * 64, **options)
            self.assertEqual(single, (selected, (role,) * 32))
        for changes in ({"seed": 20}, {"epoch": 2}):
            self.assertNotEqual(first, sample_epoch_context("slide", "target", genes, roles, **{**options, **changes}))
        self.assertNotEqual(first, sample_epoch_context("other", "target", genes, roles, **options))
        self.assertNotEqual(first, sample_epoch_context("slide", "other", genes, roles, **options))

    def test_small_empty_and_all_stable_pools_preserve_rank(self):
        genes, roles = ("D0", "C0", "C1", "D1", "C2"), (2, 1, 1, 2, 1)
        for stable in (0, 1, 16):
            for epoch in (0, 1):
                self.assertEqual(
                    sample_epoch_context("s", "g", genes, roles, per_role=3, stable_per_role=stable, epoch=epoch, seed=0),
                    (("C0", "C1", "C2", "D0", "D1"), (1, 1, 1, 2, 2)),
                )
        self.assertEqual(sample_epoch_context("s", "g", (), (), per_role=2, stable_per_role=1, epoch=0, seed=0), ((), ()))
        for stable in (2, 8):
            self.assertEqual(
                sample_epoch_context("s", "g", genes, roles, per_role=2, stable_per_role=stable, epoch=0, seed=0),
                (("C0", "C1", "D0", "D1"), (1, 1, 2, 2)),
            )
        mixed, mixed_roles = sample_epoch_context(
            "s", "g", genes, roles, per_role=2, stable_per_role=0, epoch=0, seed=0,
        )
        self.assertEqual(mixed[2:], ("D0", "D1"))
        self.assertEqual(mixed_roles, (1, 1, 2, 2))


class EvidencePipelineTests(unittest.TestCase):
    def setUp(self):
        self.slide = _slide()
        self.coords = self.slide.obsm["spatial"]

    def test_spatial_edges_match_undirected_knn_and_handle_tiny_slides(self):
        neighbors = deterministic_knn_indices(self.coords, 4)
        expected = sorted({tuple(sorted((row, int(col)))) for row in range(len(neighbors)) for col in neighbors[row]})
        actual = build_spatial_edges(self.coords, 4)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(np.all(actual[:, 0] < actual[:, 1]))
        self.assertEqual(build_spatial_edges(self.coords[:1]).shape, (0, 2))
        self.assertEqual(build_spatial_edges(self.coords[:0]).shape, (0, 2))
        with self.assertRaises(ValueError):
            build_spatial_edges(self.coords, -1)

    def test_block_context_shapes_reproducibility_and_legacy_construction(self):
        context = build_slide_permutation_context(self.coords, block_size=8, n_permutations=7, n_bootstrap=9)
        repeated = build_slide_permutation_context(self.coords, block_size=8, n_permutations=7, n_bootstrap=9)
        self.assertEqual(context.blocks.shape, (64,))
        self.assertEqual(context.permutation_indices.shape, (7, 8))
        self.assertEqual(context.bootstrap_indices.shape, (9, 8))
        np.testing.assert_array_equal(np.sort(context.permutation_indices, axis=1), np.tile(np.arange(8), (7, 1)))
        np.testing.assert_array_equal(context.blocks, repeated.blocks)
        np.testing.assert_array_equal(context.bootstrap_indices, repeated.bootstrap_indices)
        self.assertIsNone(SlidePermutationContext(context.blocks, context.permutation_indices).bootstrap_indices)
        for n in (0, 1):
            tiny = build_slide_permutation_context(self.coords[:n], n_permutations=0, n_bootstrap=3)
            self.assertEqual(tiny.permutation_indices.shape, (0, n))
            self.assertEqual(tiny.bootstrap_indices.shape, (3, n))

    def test_multi_k_domains_sparse_dense_and_small_slide_clamping(self):
        kwargs = dict(k_values=(2, 3, 18), ring_ks=(2, 4, 8, 12), max_domain_genes=8)
        sparse_labels = build_multi_k_domains(self.slide.X, self.coords, **kwargs)
        dense_labels = build_multi_k_domains(self.slide.X.toarray(), self.coords, **kwargs)
        self.assertEqual(list(sparse_labels), [2, 3, 18])
        for k, labels in sparse_labels.items():
            self.assertEqual(labels.shape, (64,))
            self.assertGreaterEqual(len(np.unique(labels)), 2)
            np.testing.assert_array_equal(labels, dense_labels[k])
        for n in (0, 1, 2, 4, 5):
            labels = build_multi_k_domains(self.slide.X[:n, :1], self.coords[:n], k_values=(6, 8))
            self.assertEqual(list(labels), [6, 8])
            np.testing.assert_array_equal(labels[6], labels[8])
            self.assertEqual(labels[6].shape, (n,))
            if n >= 4:
                self.assertEqual(len(np.unique(labels[6])), 2)

    def test_primary_block_permutation_matches_manual_weighted_null(self):
        blocks = np.repeat(np.arange(4), 8)
        expression = np.repeat([8.0, 4.0, 0.0, 0.0], 8)
        labels = np.where(np.arange(32) < 16, "source", "background")
        permutations = np.asarray(list(itertools.permutations(range(4))))
        context = SlidePermutationContext(blocks, permutations)
        edges = np.column_stack((np.arange(31), np.arange(1, 32)))
        frame = compute_primary_source_evidence(expression, {2: labels}, context, edges, slide_id="s", gene_id="g", min_domain_spots=4)
        row = frame.set_index("domain").loc["source"]
        null = (np.array([8, 4, 0, 0])[permutations] * np.array([0.5, 0.5, -0.5, -0.5])).sum(axis=1)
        self.assertEqual(row.delta_mean, 6)
        self.assertEqual(row.delta_prevalence, 1)
        self.assertEqual(row.p_amount, (1 + np.sum(null >= 6)) / 25)
        self.assertEqual(row.largest_component_fraction, 1)
        self.assertEqual(row.p_join, 1)
        self.assertEqual(set(frame.slide_id), {"s"})
        self.assertTrue(frame[["p_amount", "p_prevalence", "p_join"]].ge(0).all().all())

    def test_primary_join_null_detects_clustered_subset(self):
        n = 100
        expression = np.zeros(n)
        expression[:10] = 5
        labels = np.repeat(["source", "background"], 50)
        blocks = np.repeat(np.arange(10), 10)
        context = SlidePermutationContext(blocks, np.stack([np.roll(np.arange(10), i % 10) for i in range(199)]))
        edges = np.column_stack((np.arange(n - 1), np.arange(1, n)))
        frame = compute_primary_source_evidence(expression, {2: labels}, context, edges, slide_id="s", gene_id="g")
        row = frame.set_index("domain").loc["source"]
        self.assertLess(row.p_join, 0.05)
        self.assertAlmostEqual(row.join_rate, 9 / 49)
        self.assertEqual(row.largest_component_fraction, 1)

    def test_ring_bootstrap_positive_contrast_and_empty_ring_abstention(self):
        labels = self.slide.obs.domain.to_numpy()
        expression = np.where(labels == "left", 8.0, 0.0)
        context = build_slide_permutation_context(self.coords, block_size=8, n_bootstrap=99)
        edges = build_spatial_edges(self.coords, 4)
        neighbors = deterministic_knn_indices(self.coords, 4)
        frame = compute_local_ring_evidence(expression, {2: labels}, context, edges, neighbors, slide_id="s", gene_id="g")
        rows = frame.set_index("domain")
        self.assertEqual(rows.loc["left", "ring_lcb95_mean"], 8)
        self.assertTrue(rows.loc["left", "local_ring_source_certified"])
        self.assertFalse(rows.loc["right", "local_ring_source_certified"])
        empty = compute_local_ring_evidence(expression, {1: np.zeros(64)}, context, edges, neighbors, slide_id="s", gene_id="g")
        self.assertTrue(empty.ring_lcb95_mean.isna().all())
        self.assertFalse(empty.local_ring_source_certified.any())

    def test_evidence_excludes_invalid_domain_spots(self):
        labels = self.slide.obs.domain.to_numpy()
        expression = np.where(labels == "left", 5.0, 0.0)
        valid = np.ones(64, dtype=bool)
        valid[-1] = False
        context = build_slide_permutation_context(self.coords, n_permutations=19, n_bootstrap=19)
        edges = build_spatial_edges(self.coords)
        kwargs = dict(slide_id="s", gene_id="g", domain_valid_mask=valid)
        expected = compute_primary_source_evidence(expression, {2: labels}, context, edges, **kwargs)
        expression[-1] = 1e8
        actual = compute_primary_source_evidence(expression, {2: labels}, context, edges, **kwargs)
        pd.testing.assert_frame_equal(actual, expected)
        self.assertEqual(int(actual.n_spots.sum()), 63)
        no_valid = compute_primary_source_evidence(expression, {2: labels}, context, edges, slide_id="s", gene_id="g", domain_valid_mask=np.zeros(64, dtype=bool))
        self.assertTrue(no_valid.empty)
        self.assertIn("p_amount", no_valid.columns)


class SupervisionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.source = _slide()
        self.kwargs = dict(context_config=_context(), supervision_config=_supervision())

    def test_automatic_gene_selection_is_informative_and_layer_aware(self):
        selected = select_training_genes(self.source, max_genes=4)
        self.assertIn("G0", selected)
        self.assertNotIn("G10", selected)
        self.assertNotIn("G11", selected)
        self.assertEqual(selected, select_training_genes(_slide(dense=True), max_genes=4))
        self.source.layers["zeros"] = self.source.X * 0
        self.assertEqual(select_training_genes(self.source, matrix_layer="zeros"), [])
        self.source.var["symbol"] = self.source.var_names
        self.assertEqual(select_training_genes(self.source, max_genes=4, symbol_column="symbol"), selected)

    def test_prepare_auto_multik_and_explicit_contexts_preserve_target_exclusion(self):
        prepared = prepare_slide_supervision(self.source, genes=["G0", "G1", "G11"], allow_uncertified=True, **self.kwargs)
        self.assertEqual(list(prepared.labels_by_k), [2, 3])
        self.assertEqual(prepared.target_genes, ("G0", "G1"))
        self.assertEqual(set(prepared.spot_labels), {"G0", "G1"})
        manual = prepare_slide_supervision(
            self.source, genes=["G0"], labels_by_k={2: self.source.obs.domain.to_numpy()},
            contexts={"G0": ("G0", "G2", "G3")}, roles={"G0": (1, 1, 2)},
            allow_uncertified=True, **self.kwargs,
        )
        batch = next(iter(SupervisionBatchLoader([manual], shuffle=False)))
        self.assertFalse(np.any((batch["context_gene_ids"] == batch["target_gene_id"][:, None]) & batch["context_mask"]))
        self.assertEqual(set(batch["context_role_ids"][batch["context_mask"]]), {1, 2})

    def test_domain_column_certification_and_nan_empty_abstention(self):
        self.source.obs.loc["s0", "domain"] = np.nan
        self.source.obs.loc["s1", "domain"] = ""
        prepared = prepare_slide_supervision(self.source, domain_column="domain", genes=["G0"], **self.kwargs)
        self.assertEqual(prepared.target_genes, ("G0",))
        self.assertEqual(list(prepared.labels_by_k), [2])
        labels = prepared.spot_labels["G0"]
        self.assertTrue((labels.iloc[:2].label == "candidate").all())
        self.assertTrue((labels.iloc[:2].drop(columns="label") == 0).all().all())
        self.assertIn("positive", labels.label.tolist())
        self.assertEqual(SupervisionBatchLoader([prepared]).n_samples, 62)

    def test_prefixed_gene_names_resolve_to_the_canonical_vocabulary(self):
        self.source.var_names = [f"MOUSE:{name}" for name in self.source.var_names]
        identity = GeneIdentityStore.canonical_index(self.source.var_names)
        prepared = prepare_slide_supervision(
            self.source, genes=["G0"], gene_identity_store=identity,
            allow_uncertified=True, **self.kwargs,
        )
        self.assertEqual(prepared.target_genes, ("MOUSE:G0",))
        batch = next(iter(SupervisionBatchLoader([prepared])))
        np.testing.assert_array_equal(batch["target_gene_id"], identity.encode("MOUSE:G0"))

    def test_exact_gene_names_preserve_target_context_and_label_alignment(self):
        """Resolve exact species and bare names before ambiguous stripped aliases."""
        self.source.var_names = [
            "HUMAN:ACTB", "MOUSE:ACTB", "HUMAN:GAPDH", "MOUSE:GAPDH", "ACTB", "GAPDH",
            *self.source.var_names[6:],
        ]
        contexts = {
            "mouse:Actb": ("mouse:Gapdh", "human:Gapdh"),
            "actb": ("gapdh",),
        }
        roles = {"mouse:Actb": (1, 2), "actb": (1,)}
        with mock.patch(
            "wand.train.dataset._label_target_gene", wraps=training_dataset._label_target_gene
        ) as label_target:
            prepared = prepare_slide_supervision(
                self.source, genes=["mouse:Actb", "actb"], contexts=contexts, roles=roles,
                domain_column="domain", allow_uncertified=True, **self.kwargs,
            )
        self.assertEqual(prepared.target_genes, ("MOUSE:ACTB", "ACTB"))
        self.assertEqual(prepared.contexts, {
            "MOUSE:ACTB": ("MOUSE:GAPDH", "HUMAN:GAPDH"), "ACTB": ("GAPDH",),
        })
        self.assertEqual(prepared.roles, {"MOUSE:ACTB": (1, 2), "ACTB": (1,)})
        counts = self.source.X.toarray()
        for call, gene, column in zip(label_target.call_args_list, prepared.target_genes, (1, 4)):
            self.assertEqual(call.kwargs["gene"], gene)
            expected = np.log1p(1.0e4 * counts[:, column] / counts.sum(axis=1))
            np.testing.assert_allclose(call.args[0], expected, rtol=1e-6)
        self.assertEqual(label_target.call_count, 2)

    def test_uncertified_genes_require_opt_in_without_fabricated_positives(self):
        settings = replace(_supervision(), min_domain_spots=1000, n_bootstrap=0)
        kwargs = dict(genes=["G0"], context_config=_context(), supervision_config=settings)
        strict = prepare_slide_supervision(self.source, **kwargs)
        self.assertEqual(strict.target_genes, ())
        retained = prepare_slide_supervision(self.source, allow_uncertified=True, **kwargs)
        self.assertEqual(retained.target_genes, ("G0",))
        self.assertFalse(retained.spot_labels["G0"].exist_target.any())
        self.assertNotIn("positive", retained.spot_labels["G0"].label.tolist())

    def test_targets_without_valid_context_genes_are_excluded_from_supervision(self):
        prepared = prepare_slide_supervision(
            self.source,
            genes=["G0", "G1", "G2", "G3"],
            contexts={"G0": ("G2", "G3"), "G1": (), "G2": ("MISSING",), "G3": ("G3",)},
            roles={"G0": (1, 2), "G1": (), "G2": (1,), "G3": (2,)},
            domain_column="domain",
            allow_uncertified=True,
            **self.kwargs,
        )
        self.assertEqual(prepared.target_genes, ("G0",))
        self.assertEqual(set(prepared.spot_labels), {"G0"})
        self.assertEqual(set(prepared.contexts), {"G0"})
        self.assertEqual(set(prepared.roles), {"G0"})

    def test_loader_lazy_sampling_labels_and_reproducible_epoch_shuffle(self):
        prepared = prepare_slide_supervision(self.source, genes=["G0", "G1"], allow_uncertified=True, **self.kwargs)
        frame = prepared.spot_labels["G0"]
        frame.loc[:3, "label"] = ["positive", "negative", "hard_negative", "candidate"]
        fixed = iter_supervision_batches([prepared], batch_size=7, shuffle=False)
        self.assertEqual(len(fixed), 20)
        batches = list(fixed)
        self.assertEqual(sum(len(batch["label_class"]) for batch in batches), 128)
        np.testing.assert_array_equal(batches[0]["label_class"][:4], [0, 1, 2, 3])
        np.testing.assert_array_equal(batches[0]["sample_weight"], np.ones(7, dtype=np.float32))
        direct = prepared.cache.batch_sample(np.arange(7), "G0", context_genes=prepared.contexts["G0"], context_roles=prepared.roles["G0"])
        np.testing.assert_array_equal(batches[0]["context_features"], direct["context_features"])
        one = SupervisionBatchLoader([prepared], batch_size=7, seed=8)
        two = SupervisionBatchLoader([prepared], batch_size=7, seed=8)
        epochs = []
        for _ in range(2):
            first = list(one)
            second = list(two)
            for left, right in zip(first, second):
                for field in left:
                    np.testing.assert_array_equal(left[field], right[field])
            epochs.append(np.concatenate([batch["context_features"] for batch in first]))
        self.assertFalse(np.array_equal(*epochs))
        self.assertEqual(len(list(fixed)), 20)

    def test_wide_pool_role_caps_preserve_contrast_and_eligibility(self):
        contexts = {"G0": tuple(f"G{i}" for i in range(2, 10))}
        roles = {"G0": (1,) * 4 + (2,) * 4}
        prepared = prepare_slide_supervision(
            self.source, genes=["G0"], contexts=contexts, roles=roles,
            domain_column="domain", allow_uncertified=True, **self.kwargs,
        )
        fixed = iter_supervision_batches([prepared], per_role=2, shuffle=False)
        batch = next(iter(fixed))
        self.assertEqual(batch["context_role_ids"][0].tolist(), [1, 1, 2, 2])
        self.assertEqual(prepared.contexts["G0"], contexts["G0"])
        identity = GeneIdentityStore(13, {"G0": 1, **{f"G{i}": 1 for i in range(2, 6)}, "G6": 2})
        retained = prepare_slide_supervision(
            self.source, genes=["G0"], contexts=contexts, roles=roles,
            gene_identity_store=identity, domain_column="domain", allow_uncertified=True, **self.kwargs,
        )
        self.assertEqual(retained.target_genes, ("G0",))
        retained_batch = next(iter(SupervisionBatchLoader([retained], per_role=2)))
        self.assertTrue(np.any(retained_batch["context_mask"] & (retained_batch["context_role_ids"] == 2)))

    def test_loader_samples_once_per_group_and_epoch_and_ignores_shuffle_seed(self):
        contexts = {"G0": tuple(f"G{i}" for i in range(2, 10))}
        roles = {"G0": (1,) * 4 + (2,) * 4}
        prepared = prepare_slide_supervision(
            self.source, slide_id="native", genes=["G0"], contexts=contexts, roles=roles,
            domain_column="domain", allow_uncertified=True, **self.kwargs,
        )
        options = dict(batch_size=8, per_role=2, context_resampling=True, context_stable_per_role=1, resampling_seed=23)
        first = iter_supervision_batches([prepared], shuffle=False, **options)
        other = SupervisionBatchLoader([prepared], shuffle=True, seed=99, **options)
        with mock.patch("wand.train.dataset.sample_epoch_context", wraps=sample_epoch_context) as sample:
            for epoch in range(2):
                left, right = list(first), list(other)
                expected = sample_epoch_context("native", "G0", contexts["G0"], roles["G0"], per_role=2, stable_per_role=1, epoch=epoch, seed=23)
                expected_ids = [prepared.cache.gene_identity_store.encode(gene) for gene in expected[0]]
                for batch in left + right:
                    np.testing.assert_array_equal(batch["context_gene_ids"], np.tile(expected_ids, (8, 1)))
            self.assertEqual(sample.call_count, 4)
        iterator = iter(first)
        self.assertEqual(first._epoch, 3)
        list(iterator)


class ContextResamplingTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = _slide()
        self.training = TrainConfig(epochs=2, batch_size=16, device="cpu", threads=2, seed=17)

    def ranked_contexts(self, adata, genes, *, per_role, **kwargs):
        correlation = tuple(f"G{i}" for i in range(2, 6))[:per_role]
        contrast = tuple(f"G{i}" for i in range(6, 10))[:per_role]
        return ({"G0": correlation + contrast}, {"G0": (1,) * len(correlation) + (2,) * len(contrast)})

    def test_training_on_off_selects_pool_and_reuses_epoch_contexts(self):
        original = training_dataset.SlideNicheCache.batch_sample
        for enabled, seed in ((True, 17), (False, 17), (True, None)):
            with self.subTest(enabled=enabled, seed=seed):
                active = []

                def record(cache, indices, target, *, context_genes, context_roles):
                    active.append((tuple(context_genes), tuple(context_roles)))
                    return original(cache, indices, target, context_genes=context_genes, context_roles=context_roles)

                with mock.patch("wand.train.dataset.select_context_genes", side_effect=self.ranked_contexts) as select:
                    with mock.patch.object(training_dataset.SlideNicheCache, "batch_sample", record):
                        with mock.patch("wand.train.dataset.sample_epoch_context", wraps=sample_epoch_context) as sample:
                            summary = train_from_anndata(
                                [self.source], self.root / f"train_{enabled}_{seed}", genes=["G0"], domain_column="domain",
                                model_config=_model(), context_config=_context(), supervision_config=_supervision(),
                                train_config=replace(self.training, seed=seed, context_resampling=enabled, context_stable_per_role=1, context_pool_per_role=4),
                            )
                self.assertEqual(select.call_args.kwargs["per_role"], 4 if enabled else 2)
                self.assertEqual(len(active), 8)
                for epoch in range(2):
                    self.assertTrue(all(value == active[epoch * 4] for value in active[epoch * 4:epoch * 4 + 4]))
                if enabled:
                    self.assertEqual(sample.call_count, 2)
                    self.assertEqual([call.kwargs["epoch"] for call in sample.call_args_list], [0, 1])
                    self.assertEqual(sample.call_args.kwargs["seed"], seed or 0)
                    self.assertNotEqual(active[0], active[4])
                    self.assertEqual(active[0][0][::2], ("G2", "G6"))
                else:
                    sample.assert_not_called()
                    self.assertEqual(active[0], (("G2", "G3", "G6", "G7"), (1, 1, 2, 2)))
                    self.assertEqual(active[0], active[4])
                metadata = json.loads(Path(summary["history_path"]).read_text())
                self.assertEqual(metadata["train"]["context_resampling"], enabled)
                self.assertIsNone(summary["embedding_init"])

    def test_cli_resampling_flags_override_config_and_drive_real_training(self):
        path, config = self.root / "slide.h5ad", self.root / "train.json"
        self.source.write_h5ad(path)
        for enabled in (True, False):
            config.write_text(json.dumps({
                "model": _model().to_dict(), "context": _context().to_dict(),
                "supervision": _supervision().to_dict(),
                "train": replace(self.training, context_resampling=not enabled, context_stable_per_role=0, context_pool_per_role=2).to_dict(),
            }))
            output = self.root / f"cli_{enabled}"
            with mock.patch("wand.train.dataset.select_context_genes", side_effect=self.ranked_contexts) as select:
                with mock.patch("wand.train.dataset.sample_epoch_context", wraps=sample_epoch_context) as sample:
                    with contextlib.redirect_stdout(io.StringIO()):
                        train_main([
                            "--input", str(path), "--output-dir", str(output), "--config", str(config),
                            "--domain-column", "domain", "--genes", "G0", "--context-stable-per-role", "1",
                            "--context-pool-per-role", "4", "--context-resampling" if enabled else "--no-context-resampling",
                        ])
            self.assertEqual(select.call_args.kwargs["per_role"], 4 if enabled else 2)
            self.assertEqual(sample.call_count, 2 if enabled else 0)
            metadata = json.loads((output / "training_history.json").read_text())
            self.assertEqual(metadata["train"]["context_resampling"], enabled)
            self.assertEqual(metadata["train"]["context_stable_per_role"], 1)
            self.assertEqual(metadata["train"]["context_pool_per_role"], 4)
            WANDPredictor(checkpoint=output / "model.pt", device="cpu")


class TrainingClosedLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.source = _slide()
        cls.training = TrainConfig(epochs=2, batch_size=32, learning_rate=0.001, seed=17, device="cpu", threads=2)
        cls.scratch = train_from_anndata(
            [cls.source], cls.root / "scratch", genes=["G0", "G1"], domain_column="domain",
            model_config=_model(), context_config=_context(), supervision_config=_supervision(),
            train_config=cls.training,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def assert_valid_prediction(self, checkpoint):
        predictor = WANDPredictor(checkpoint=checkpoint, device="cpu")
        generated, scores = predictor.denoise_adata(self.source, genes=["G0", "G1"], context_config=_context())
        raw = generated.layers["raw_counts"].toarray()
        denoised = generated.layers["denoised_counts"].toarray()
        self.assertTrue(np.isfinite(denoised).all())
        self.assertTrue((denoised >= 0).all())
        self.assertTrue((denoised <= raw).all())
        np.testing.assert_array_equal(denoised[raw == 0], 0)
        self.assertEqual(scores["C_exist"].shape, (64, 2))

    def _prepared_model_and_batches(self):
        model, _ = load_model_checkpoint(self.scratch["checkpoint"], device="cpu")
        slide = prepare_slide_supervision(
            self.source, genes=["G0"], domain_column="domain",
            context_config=_context(), supervision_config=_supervision(),
        )
        return model, list(SupervisionBatchLoader([slide], batch_size=32, shuffle=False))

    def test_gradient_clipping_precedes_optimizer_steps_and_callbacks_are_deterministic(self):
        model, batches = self._prepared_model_and_batches()
        events, clipped_norms, callbacks = [], [], []
        original_clip = torch.nn.utils.clip_grad_norm_
        original_step = torch.optim.AdamW.step

        def clip(parameters, max_norm):
            parameters = list(parameters)
            result = original_clip(parameters, max_norm)
            clipped_norms.append(float(torch.linalg.vector_norm(torch.stack([
                torch.linalg.vector_norm(parameter.grad) for parameter in parameters
                if parameter.grad is not None
            ]))))
            events.append("clip")
            return result

        def step(optimizer, *args, **kwargs):
            events.append("step")
            return original_step(optimizer, *args, **kwargs)

        config = replace(self.training, grad_clip_norm=0.0001)
        with mock.patch("torch.nn.utils.clip_grad_norm_", side_effect=clip) as clipped, mock.patch.object(torch.optim.AdamW, "step", step):
            with self.assertLogs("wand.train", level="INFO") as logged:
                history = fit_batches(
                    model, batches, config=config,
                    on_epoch_end=lambda epoch, record: callbacks.append((epoch, record.copy())),
                )
        self.assertEqual(events, ["clip", "step"] * (len(batches) * config.epochs))
        self.assertEqual(clipped.call_count, len(batches) * config.epochs)
        self.assertTrue(all(norm <= config.grad_clip_norm * 1.001 for norm in clipped_norms))
        self.assertEqual(callbacks, list(enumerate(history, start=1)))
        self.assertTrue(all(set(record) == {"epoch", "mean_loss", "steps", "lr"} for record in history))
        self.assertEqual(len(logged.output), config.epochs)
        for message in logged.output:
            for field in ("epoch", "mean_loss", "lr", "steps"):
                self.assertIn(field, message.lower())
        other, _ = self._prepared_model_and_batches()
        repeated = fit_batches(other, batches, config=self.training, grad_clip_norm=0.0001)
        self.assertEqual(history, repeated)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, other.state_dict()[name], rtol=0, atol=0)

    def test_amp_unscales_before_clipping_and_scaler_step(self):
        model, batches = self._prepared_model_and_batches()
        events = []
        scaler = mock.Mock()
        scaler.scale.side_effect = lambda loss: loss
        scaler.unscale_.side_effect = lambda optimizer: events.append("unscale")
        scaler.step.side_effect = lambda optimizer: (events.append("step"), optimizer.step())
        scaler.update.side_effect = lambda: events.append("update")
        original_as_tensor = torch.as_tensor
        original_clip = torch.nn.utils.clip_grad_norm_

        def cpu_tensor(value, **kwargs):
            return original_as_tensor(value, **{**kwargs, "device": "cpu"})

        def clip(parameters, max_norm):
            events.append("clip")
            return original_clip(parameters, max_norm)

        with mock.patch.object(model, "to", return_value=model), mock.patch("wand.train.trainer.torch.as_tensor", side_effect=cpu_tensor):
            with mock.patch("wand.train.trainer.torch.amp.autocast", side_effect=lambda **kwargs: contextlib.nullcontext()), mock.patch("wand.train.trainer.torch.amp.GradScaler", return_value=scaler) as make_scaler:
                with mock.patch("torch.nn.utils.clip_grad_norm_", side_effect=clip):
                    fit_batches(model, batches[:1], epochs=1, device="cuda", use_amp=True, grad_clip_norm=0.5)
        make_scaler.assert_called_once_with("cuda", enabled=True)
        self.assertEqual(events, ["unscale", "clip", "step", "update"])

    def test_gradient_clipping_defaults_to_enabled_and_rejects_nonpositive_values(self):
        model, batches = self._prepared_model_and_batches()
        with mock.patch("torch.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            fit_batches(model, batches[:1], epochs=1, device="cpu")
        self.assertEqual(clip.call_count, 1)
        self.assertEqual(clip.call_args.args[1], 1.0)
        for options in (
            {"config": replace(self.training, epochs=1)},
            {"config": replace(self.training, epochs=1, grad_clip_norm=0.25)},
        ):
            with self.subTest(options=options), mock.patch("torch.nn.utils.clip_grad_norm_") as clip:
                fit_batches(model, batches[:1], **options)
            self.assertEqual(clip.call_count, 1)
            self.assertEqual(clip.call_args.args[1], options["config"].grad_clip_norm)
        for options in (
            {"grad_clip_norm": None},
            {"config": replace(self.training, epochs=1), "grad_clip_norm": None},
            {"config": replace(self.training, epochs=1, grad_clip_norm=None)},
        ):
            with self.subTest(options=options), mock.patch("torch.nn.utils.clip_grad_norm_") as clip:
                fit_batches(model, batches[:1], epochs=1, device="cpu", **options)
            clip.assert_not_called()
        for value in (0.0, -0.5, float("nan")):
            for options in ({"grad_clip_norm": value}, {"config": replace(self.training, grad_clip_norm=value)}):
                with self.subTest(value=value, options=options):
                    with self.assertRaisesRegex(ValueError, "grad_clip_norm"):
                        fit_batches(model, batches, epochs=1, device="cpu", **options)

    def test_seed_none_disables_seeding_and_omission_inherits_config(self):
        model, batches = self._prepared_model_and_batches()
        for configured_seed, overrides, expected in (
            (42, {}, 42),
            (17, {}, 17),
            (17, {"seed": None}, None),
            (None, {}, None),
            (17, {"seed": 23}, 23),
        ):
            with self.subTest(configured_seed=configured_seed, overrides=overrides):
                config = replace(self.training, epochs=1, seed=configured_seed)
                with mock.patch("torch.manual_seed") as seed, mock.patch("torch.cuda.is_available", return_value=False):
                    fit_batches(model, batches[:1], config=config, **overrides)
                if expected is None:
                    seed.assert_not_called()
                else:
                    seed.assert_called_once_with(expected)

    def test_fit_batches_optional_threads(self):
        model, batches = self._prepared_model_and_batches()
        for threads in (None, 2):
            with self.subTest(threads=threads), mock.patch("torch.set_num_threads") as set_threads:
                fit_batches(model, batches[:1], config=replace(self.training, epochs=1, threads=threads))
            if threads is None:
                set_threads.assert_not_called()
            else:
                set_threads.assert_called_once_with(threads)
        with mock.patch("torch.set_num_threads") as set_threads:
            with self.assertRaisesRegex(ValueError, "threads"):
                fit_batches(model, batches[:1], config=replace(self.training, epochs=1, threads=0))
        set_threads.assert_not_called()

    def test_fit_batches_auto_device_falls_back_to_cpu(self):
        model, batches = self._prepared_model_and_batches()
        with mock.patch("torch.cuda.is_available", return_value=False):
            history = fit_batches(
                model, batches[:1], config=replace(self.training, epochs=1, device="auto")
            )
        self.assertEqual(len(history), 1)
        self.assertEqual(next(model.parameters()).device, torch.device("cpu"))

    def test_training_none_threads_preserves_runtime_thread_count(self):
        with mock.patch("torch.set_num_threads") as set_threads:
            summary = train_from_anndata(
                [self.source], self.root / "default_threads", genes=["G0"], domain_column="domain",
                init_checkpoint=self.scratch["checkpoint"], context_config=_context(),
                supervision_config=_supervision(),
                train_config=replace(self.training, epochs=1, threads=None),
            )
        set_threads.assert_not_called()
        self.assertTrue(Path(summary["checkpoint"]).is_file())

    def test_training_validates_control_options_before_preparing_slides(self):
        for options in ({"grad_clip_norm": 0.0}, {"grad_clip_norm": -1.0}, {"grad_clip_norm": float("nan")}, {"checkpoint_every": 0}, {"checkpoint_every": -1}, {"threads": 0}, {"threads": -1}, {"context_stable_per_role": -1}, {"context_pool_per_role": 0}):
            with self.subTest(options=options), mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
                with self.assertRaisesRegex(ValueError, next(iter(options))):
                    train_from_anndata([self.source], self.root / "invalid", train_config=replace(self.training, **options))
                prepare.assert_not_called()

    def test_periodic_checkpoints_are_portable_and_load_at_each_epoch(self):
        output = self.root / "periodic"
        original_save = save_model_checkpoint
        snapshots = []

        def save(path, model, config, **kwargs):
            self.assertTrue((output / "gene_vocabulary.json").is_file())
            saved = original_save(path, model, config, **kwargs)
            WANDPredictor(checkpoint=saved, device="cpu")
            snapshots.append(Path(saved).name)
            return saved

        with mock.patch("wand.train.trainer.save_model_checkpoint", side_effect=save):
            with self.assertLogs("wand.train", level="INFO") as logged:
                summary = train_from_anndata(
                    [self.source], output, genes=["G0"], domain_column="domain",
                    model_config=_model(), context_config=_context(), supervision_config=_supervision(),
                    train_config=replace(self.training, grad_clip_norm=1.0, checkpoint_every=1),
                )
        self.assertEqual(snapshots, ["model_epoch_1.pt", "model_epoch_2.pt", "model.pt"])
        for epoch in (1, 2):
            checkpoint = output / f"model_epoch_{epoch}.pt"
            self.assertEqual(torch.load(checkpoint, weights_only=False)["completed_epoch"], epoch)
            self.assert_valid_prediction(checkpoint)
            self.assertTrue(any(str(checkpoint) in message for message in logged.output))
        self.assertTrue(any(str(summary["checkpoint"]) in message for message in logged.output))
        self.assertTrue(any("slides=1" in message and "genes=1" in message and "samples=64" in message for message in logged.output))
        periodic, _ = load_model_checkpoint(output / "model_epoch_2.pt", device="cpu")
        final, _ = load_model_checkpoint(summary["checkpoint"], device="cpu")
        for name, value in final.state_dict().items():
            torch.testing.assert_close(value, periodic.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(list((self.root / "scratch").glob("model_epoch_*.pt")), [])

    def test_checkpoint_interval_skips_nonmultiple_epochs(self):
        output = self.root / "every_two"
        train_from_anndata(
            [self.source], output, genes=["G0"], domain_column="domain",
            init_checkpoint=self.scratch["checkpoint"], context_config=_context(),
            supervision_config=_supervision(), train_config=replace(self.training, checkpoint_every=2),
        )
        self.assertFalse((output / "model_epoch_1.pt").exists())
        self.assertTrue((output / "model_epoch_2.pt").is_file())

    def test_scratch_checkpoint_is_portable_and_predicts_bounded_counts(self):
        self.assertEqual(self.scratch["n_samples"], 128)
        self.assertEqual(self.scratch["trained_genes"], ["G0", "G1"])
        history = json.loads(Path(self.scratch["history_path"]).read_text())
        self.assertEqual(len(history["history"]), 2)
        self.assertTrue(all(row["steps"] == 4 and np.isfinite(row["mean_loss"]) for row in history["history"]))
        self.assertEqual(history["n_slides"], 1)
        self.assertIsNone(history["init_checkpoint"])
        moved = self.root / "portable"
        shutil.copytree(self.root / "scratch", moved)
        predictor = WANDPredictor(checkpoint=moved / "model.pt", device="cpu")
        self.assertEqual(predictor.config["gene_vocabulary"], "gene_vocabulary.json")
        self.assertEqual(predictor.config["gene_embedding_size"], 13)
        self.assert_valid_prediction(moved / "model.pt")

    def test_default_inference_keeps_deterministic_top32_without_training_resampling(self):
        self.assertEqual(ContextConfig().per_role, 32)
        expected = select_context_genes(self.source, ["G0"], per_role=32, matrix_layer="X")
        selected = []

        def select(*args, **kwargs):
            result = select_context_genes(*args, **kwargs)
            selected.append(result)
            return result

        predictor = WANDPredictor(checkpoint=self.scratch["checkpoint"], device="cpu")
        with mock.patch("wand.inference.predictor.select_context_genes", side_effect=select):
            with mock.patch("wand.train.dataset.sample_epoch_context") as resample:
                first, left_scores = predictor.denoise_adata(self.source, genes=["G0"])
                second, right_scores = predictor.denoise_adata(self.source, genes=["G0"])
                slide_path = self.root / "default_inference.h5ad"
                self.source.write_h5ad(slide_path)
                for run in range(2):
                    infer_main([
                        "--input", str(slide_path), "--checkpoint", self.scratch["checkpoint"],
                        "--genes", "G0", "--output-dir", str(self.root / f"default_infer_{run}"),
                        "--device", "cpu", "--threads", "2", "--matrix-layer", "X",
                    ])
        resample.assert_not_called()
        self.assertEqual(selected, [expected] * 4)
        np.testing.assert_array_equal(first.layers["denoised_counts"].toarray(), second.layers["denoised_counts"].toarray())
        for name in left_scores:
            np.testing.assert_array_equal(left_scores[name], right_scores[name])
        with np.load(self.root / "default_infer_0" / "scores.npz") as left:
            with np.load(self.root / "default_infer_1" / "scores.npz") as right:
                for name in left.files:
                    np.testing.assert_array_equal(left[name], right[name])

    def test_fit_updates_weights_preserves_structure_and_copies_vocabulary(self):
        before = torch.load(self.scratch["checkpoint"], weights_only=False)
        fitted = train_from_anndata(
            [self.source], self.root / "fit", genes=["G0"], domain_column="domain",
            init_checkpoint=self.scratch["checkpoint"], model_config=ModelConfig(hidden_dim=32),
            context_config=ContextConfig(context_gene_count=8, per_role=4, ring_ks=(2, 4, 8, 12)),
            supervision_config=_supervision(), train_config=replace(self.training, epochs=1),
        )
        after = torch.load(fitted["checkpoint"], weights_only=False)
        self.assertEqual(after["config"], before["config"])
        self.assertTrue(any(not torch.equal(before["model_state"][key], value) for key, value in after["model_state"].items()))
        self.assertEqual(Path(fitted["vocabulary"]).read_text(), Path(self.scratch["vocabulary"]).read_text())
        self.assert_valid_prediction(fitted["checkpoint"])

    def test_fit_exports_portable_config_without_extraneous_init_checkpoint_keys(self):
        dirty_dir = self.root / "dirty_init"
        dirty_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.scratch["vocabulary"], dirty_dir / "gene_vocabulary.json")
        payload = torch.load(self.scratch["checkpoint"], map_location="cpu", weights_only=False)
        payload["config"]["local_debug_manifest"] = "/tmp/private/manifest.json"
        payload["config"]["legacy_training_option"] = "unused"
        dirty_ckpt = dirty_dir / "legacy.pt"
        torch.save(payload, dirty_ckpt)

        fitted = train_from_anndata(
            [self.source], self.root / "fit_clean_cfg", genes=["G0"], domain_column="domain",
            init_checkpoint=dirty_ckpt, context_config=_context(),
            supervision_config=_supervision(), train_config=replace(self.training, epochs=1),
        )
        exported = torch.load(fitted["checkpoint"], map_location="cpu", weights_only=False)
        self.assertNotIn("local_debug_manifest", exported["config"])
        self.assertNotIn("legacy_training_option", exported["config"])
        self.assertEqual(
            set(exported["config"]),
            set(ModelConfig().to_dict()) | {"context_gene_count", "gene_vocabulary"},
        )
        self.assertEqual(exported["config"]["gene_vocabulary"], "gene_vocabulary.json")
        self.assert_valid_prediction(fitted["checkpoint"])

    def test_cli_multislide_config_overrides_fit_and_inference(self):
        paths = [self.root / "one.h5ad", self.root / "two.h5ad"]
        for index, path in enumerate(paths):
            _slide(41 + index).write_h5ad(path)
        config = self.root / "train.json"
        config.write_text(json.dumps({
            "model": _model().to_dict(), "context": _context().to_dict(),
            "supervision": _supervision().to_dict(), "loss": LossConfig(exist_weight=0.3).to_dict(),
            "train": self.training.to_dict(),
        }))
        gene_file = self.root / "genes.txt"
        gene_file.write_text("# targets\nG0\n\nG1\n")
        output = self.root / "cli"
        base = ["--input", *map(str, paths), "--config", str(config), "--domain-column", "domain", "--epochs", "1", "--lr", "0.0002", "--batch-size", "16", "--lr-schedule", "cosine", "--threads", "2", "--seed", "19", "--device", "cpu", "--matrix-layer", "counts", "--amp"]
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(base + ["--output-dir", str(output), "--genes-file", str(gene_file)])
        metadata = json.loads((output / "training_history.json").read_text())
        self.assertEqual(metadata["n_slides"], 2)
        self.assertEqual(metadata["n_samples"], 256)
        self.assertEqual(metadata["train"]["batch_size"], 16)
        self.assertEqual(metadata["train"]["learning_rate"], 0.0002)
        self.assertEqual(metadata["train"]["matrix_layer"], "counts")
        self.assertEqual(metadata["loss"]["exist_weight"], 0.3)
        self.assertEqual(len(metadata["history"]), 1)
        fitted = self.root / "cli_fit"
        with contextlib.redirect_stdout(io.StringIO()):
            train_main(base + ["--output-dir", str(fitted), "--genes", "G0,G1", "--init-checkpoint", str(output / "model.pt")])
        self.assert_valid_prediction(fitted / "model.pt")
        inferred = self.root / "inferred"
        infer_main(["--input", str(paths[0]), "--checkpoint", str(fitted / "model.pt"), "--genes", "G0,G1", "--output-dir", str(inferred), "--device", "cpu", "--threads", "2"])
        result = ad.read_h5ad(inferred / "WAND.h5ad")
        self.assertTrue((result.layers["denoised_counts"].toarray() <= result.layers["raw_counts"].toarray()).all())

    def test_empty_training_fails_clearly_and_cli_target_options_are_exclusive(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            train_from_anndata([], self.root / "empty")
        with self.assertRaisesRegex(ValueError, "No training samples"):
            train_from_anndata([self.source], self.root / "zero", genes=["G11"], model_config=_model(), context_config=_context(), supervision_config=_supervision(), train_config=replace(self.training, epochs=1))
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                train_main(["--input", "unused.h5ad", "--output-dir", "unused", "--genes", "G0", "--genes-file", "unused.txt"])
        self.assertEqual(error.exception.code, 2)

    def test_explicit_vocabulary_and_automatic_target_selection(self):
        vocabulary = self.root / "explicit_vocabulary.json"
        identity = GeneIdentityStore.canonical_index(self.source.var_names)
        vocabulary.write_text(json.dumps({"mode": "canonical_index", "genes": list(identity.gene_to_id), "embedding_size": identity.embedding_size}))
        summary = train_from_anndata(
            [self.source], self.root / "auto", max_genes=2, vocabulary=vocabulary,
            matrix_layer="counts",
            model_config=_model(), context_config=_context(), supervision_config=_supervision(),
            train_config=replace(self.training, epochs=1), allow_uncertified=True,
        )
        self.assertEqual(len(summary["trained_genes"]), 2)
        self.assertGreater(summary["n_samples"], 0)
        metadata = json.loads(Path(summary["history_path"]).read_text())
        self.assertEqual(metadata["train"]["matrix_layer"], "counts")
        self.assertEqual(self.training.matrix_layer, "X")
        self.assert_valid_prediction(summary["checkpoint"])


class CrossSpeciesTrainingTests(unittest.TestCase):
    """Exercise shared ortholog embeddings through real training and inference."""

    @classmethod
    def setUpClass(cls):
        """Train a portable checkpoint from human and mouse slides."""
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.human, cls.mouse = _slide(), _slide(42)
        cls.human.var_names = [f"H{i}" for i in range(12)]
        cls.mouse.var_names = [f"m{i}" for i in range(12)]
        cls.vocabulary = cls.root / "ortholog.json"
        cls.vocabulary.write_text(json.dumps({
            "mode": "ortholog_index", "unknown_id": 0, "embedding_size": 13,
            "genes": [f"HUMAN:H{i}" for i in range(12)],
            "species_to_gene_id": {
                "human": {f"H{i}": i + 1 for i in range(12)},
                "mouse": {f"M{i}": i + 1 for i in range(12)},
            },
        }), encoding="utf-8")
        cls.options = dict(
            max_genes=2, domain_column="domain", model_config=_model(),
            context_config=_context(), supervision_config=_supervision(),
            train_config=TrainConfig(epochs=1, batch_size=64, device="cpu", threads=2),
        )
        with mock.patch("wand.train.trainer.prepare_slide_supervision", wraps=prepare_slide_supervision) as prepare:
            with mock.patch.object(GeneIdentityStore, "from_json", wraps=GeneIdentityStore.from_json) as load:
                cls.summary = train_from_anndata(
                    [cls.human, cls.mouse, cls.human], cls.root / "joint",
                    vocabulary=cls.vocabulary, species=["human", "mouse", "human"], **cls.options,
                )
        cls.stores = [call.kwargs["gene_identity_store"] for call in prepare.call_args_list]
        cls.loads = load.call_count

    @classmethod
    def tearDownClass(cls):
        """Release temporary training artifacts."""
        cls.temp.cleanup()

    def test_joint_training_uses_species_stores_and_shares_ortholog_ids(self):
        """Use a cached store per species and produce finite portable predictions."""
        human, mouse, repeated = self.stores
        self.assertIs(human, repeated)
        self.assertIsNot(human, mouse)
        self.assertEqual(self.loads, 2)
        self.assertEqual(human.encode("H0"), mouse.encode("M0"))
        self.assertEqual(human.encode("M0"), 0)
        self.assertEqual(mouse.encode("H0"), 0)
        self.assertEqual(self.summary["n_samples"], 384)
        metadata = json.loads(Path(self.summary["history_path"]).read_text())
        self.assertEqual(metadata["n_slides"], 3)
        self.assertEqual(metadata["model"]["gene_embedding_size"], 13)
        self.assertTrue(np.isfinite(self.summary["history"][0]["mean_loss"]))
        self.assertEqual(Path(self.summary["vocabulary"]).read_text(), self.vocabulary.read_text())
        for species, slide, gene in (("human", self.human, "H0"), ("mouse", self.mouse, "M0")):
            with self.subTest(species=species):
                predictor = WANDPredictor(checkpoint=self.summary["checkpoint"], species=species, device="cpu")
                result, _ = predictor.denoise_adata(slide, genes=[gene], context_config=_context())
                raw = result.layers["raw_counts"].toarray()
                adjusted = result.layers["denoised_counts"].toarray()
                self.assertTrue(np.isfinite(adjusted).all())
                self.assertTrue(((adjusted >= 0) & (adjusted <= raw)).all())

    def test_species_string_and_single_element_sequence_broadcast(self):
        """Preserve single-species calls for multiple input slides."""
        for index, species in enumerate(("human", ["human"], ("human",))):
            with self.subTest(species=species):
                with mock.patch("wand.train.trainer.prepare_slide_supervision", wraps=prepare_slide_supervision) as prepare:
                    summary = train_from_anndata(
                        [self.human, self.human], self.root / f"broadcast_{index}",
                        vocabulary=self.vocabulary, species=species, **self.options,
                    )
                stores = [call.kwargs["gene_identity_store"] for call in prepare.call_args_list]
                self.assertIs(stores[0], stores[1])
                self.assertEqual(stores[1].encode("H0"), 1)
                self.assertEqual(summary["n_samples"], 256)

    def test_adaptation_resolves_species_vocabulary_from_checkpoint(self):
        """Adapt both species using the vocabulary saved beside the checkpoint."""
        fitted = train_from_anndata(
            [self.human, self.mouse], self.root / "adapted", species=["human", "mouse"],
            init_checkpoint=self.summary["checkpoint"], **self.options,
        )
        self.assertEqual(Path(fitted["vocabulary"]).read_text(), self.vocabulary.read_text())
        self.assertTrue(Path(fitted["checkpoint"]).is_file())

    def test_species_errors_fail_before_preparing_slides(self):
        """Reject missing vocabulary, unsupported names, and incorrect lengths."""
        for species in ([], ["human", "mouse", "human"], "rat", "Human", ["human", "rat"], [None]):
            with self.subTest(species=species), mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
                with self.assertRaisesRegex(ValueError, "species"):
                    train_from_anndata(
                        [self.human, self.mouse], self.root / "invalid_species",
                        vocabulary=self.vocabulary, species=species, **self.options,
                    )
                prepare.assert_not_called()
        with mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
            with self.assertRaisesRegex(ValueError, "ortholog_index vocabulary"):
                train_from_anndata([self.human], self.root / "missing_vocab", species="human", **self.options)
            prepare.assert_not_called()

    def test_embedding_sizes_and_all_species_gene_ids_are_validated(self):
        """Reject mismatched checkpoint sizes and out-of-range mouse IDs."""
        for size, mouse_id, message, checkpoint in (
            (14, 1, "initial checkpoint", self.summary["checkpoint"]),
            (13, 13, "gene IDs", None),
            (13, -1, "gene IDs", None),
        ):
            with self.subTest(size=size, mouse_id=mouse_id):
                payload = json.loads(self.vocabulary.read_text())
                payload["embedding_size"] = size
                payload["species_to_gene_id"]["mouse"]["M0"] = mouse_id
                path = self.root / "invalid_vocabulary.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
                    with self.assertRaisesRegex(ValueError, message):
                        train_from_anndata(
                            [self.human, self.mouse], self.root / "invalid_ids", vocabulary=path,
                            species=["human", "mouse"], init_checkpoint=checkpoint, **self.options,
                        )
                    prepare.assert_not_called()

    def test_joint_training_cli_accepts_space_and_comma_separated_species(self):
        """Train real human and mouse slides with both supported CLI spellings."""
        human_path, mouse_path = self.root / "human.h5ad", self.root / "mouse.h5ad"
        self.human.write_h5ad(human_path)
        self.mouse.write_h5ad(mouse_path)
        config = self.root / "training.json"
        config.write_text(json.dumps({
            "model": _model().to_dict(), "context": _context().to_dict(),
            "supervision": _supervision().to_dict(), "train": self.options["train_config"].to_dict(),
        }), encoding="utf-8")
        for index, tokens in enumerate((["human", "mouse"], ["human,mouse"])):
            with self.subTest(tokens=tokens):
                output = self.root / f"cli_species_{index}"
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    train_main([
                        "--input", str(human_path), str(mouse_path), "--config", str(config),
                        "--vocabulary", str(self.vocabulary), "--species", *tokens,
                        "--domain-column", "domain", "--max-genes", "2", "--output-dir", str(output),
                    ])
                summary = json.loads(stdout.getvalue())
                self.assertEqual(summary["n_samples"], 256)
                self.assertEqual(json.loads((output / "training_history.json").read_text())["n_slides"], 2)
                self.assertEqual(GeneIdentityStore.from_json(summary["vocabulary"], species="mouse").encode("M0"), 1)


class NativeVocabularyAdaptationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        architecture = replace(_model(), gene_embedding_size=13)
        self.source_model = build_model(architecture)
        with torch.no_grad():
            self.source_model.gene_embedding.weight.copy_(torch.arange(13 * 8).reshape(13, 8))
        self.source_state = {key: value.clone() for key, value in self.source_model.state_dict().items()}
        self.checkpoints = {}
        canonical = GeneIdentityStore.canonical_index(f"G{i}" for i in range(12))
        for mode in ("canonical_index", "ortholog_index"):
            directory = self.root / mode
            directory.mkdir()
            vocabulary = {
                "mode": mode, "genes": list(canonical.gene_to_id), "embedding_size": 13,
            }
            if mode == "ortholog_index":
                vocabulary["species_to_gene_id"] = {
                    "human": {f"G{i}": i + 1 for i in range(12)},
                    "mouse": {f"M{i}": 12 - i for i in range(12)},
                }
            (directory / "source_genes.json").write_text(json.dumps(vocabulary))
            self.checkpoints[mode] = save_model_checkpoint(
                directory / "source.pt", self.source_model,
                {**architecture.to_dict(), "context_gene_count": 4, "gene_vocabulary": "source_genes.json"},
            )
        self.options = dict(
            genes=["MOUSE:NATIVE0"], domain_column="domain", context_config=_context(),
            supervision_config=_supervision(), allow_uncertified=True,
            train_config=TrainConfig(epochs=1, batch_size=32, device="cpu", threads=2),
        )

    def native_slide(self, prefix="G"):
        slide = _slide()
        slide.var_names = ["MOUSE:NATIVE0", f"{prefix}1", "UNMAPPED", *(f"{prefix}{i}" for i in range(3, 12))]
        return slide

    def test_native_embedding_rows_and_backbone_before_real_finetuning(self):
        original_fit = fit_batches
        for mode, species in (("canonical_index", None), ("ortholog_index", "human"), ("ortholog_index", "mouse")):
            prefix = "M" if species == "mouse" else "G"
            source_identity = GeneIdentityStore.from_json(self.checkpoints[mode].parent / "source_genes.json", species=species)
            for mapped in (False, True):
                with self.subTest(mode=mode, species=species, mapped=mapped):
                    slide = self.native_slide(prefix)
                    expected = {
                        "MOUSE:NATIVE0": f"{prefix}0" if mapped else None,
                        f"{prefix}1": f"{prefix}2" if mapped else f"{prefix}1",
                        "UNMAPPED": None,
                        **{f"{prefix}{i}": f"{prefix}{i}" for i in range(3, 12)},
                    }
                    vocabulary = None
                    if mode == "ortholog_index" and species == "mouse" and mapped:
                        vocabulary = self.root / "target.json"
                        vocabulary.write_text(json.dumps({
                            "mode": "canonical_index", "genes": ["EXTRA_NATIVE", *reversed(slide.var_names)], "embedding_size": 14,
                        }))
                        expected["EXTRA_NATIVE"] = None
                        target_identity = GeneIdentityStore.from_json(vocabulary)
                    else:
                        target_identity = GeneIdentityStore.canonical_index(slide.var_names)
                    snapshots = []

                    def checked_fit(model, batches, **kwargs):
                        self.assertEqual(model.gene_embedding.num_embeddings, target_identity.embedding_size)
                        for name, weight in model.state_dict().items():
                            if name != "gene_embedding.weight":
                                torch.testing.assert_close(weight, self.source_state[name], rtol=0, atol=0)
                        torch.testing.assert_close(model.gene_embedding.weight[0], self.source_state["gene_embedding.weight"][0], rtol=0, atol=0)
                        for gene, source in expected.items():
                            source_id = source_identity.encode(source) if source else 0
                            torch.testing.assert_close(
                                model.gene_embedding.weight[target_identity.encode(gene)],
                                self.source_state["gene_embedding.weight"][source_id], rtol=0, atol=0,
                            )
                        snapshots.append(True)
                        return original_fit(model, batches, **kwargs)

                    mapping = {" native0 ": f" {prefix.lower()}0 ", f"{prefix}1": f"{prefix}2", f"{prefix}3": "MISSING"} if mapped else None
                    with mock.patch("wand.train.trainer.fit_batches", side_effect=checked_fit):
                        summary = train_from_anndata(
                            [slide, slide.copy()], self.root / f"fit_{mode}_{species}_{mapped}",
                            init_checkpoint=self.checkpoints[mode], adapt_vocabulary=True,
                            ortholog_map=mapping, source_species=species, vocabulary=vocabulary, **self.options,
                        )
                    self.assertEqual(snapshots, [True])
                    expected_summary = {
                        "mode": "native_vocabulary", "total_genes": len(expected),
                        "initialized_from_ortholog_map": 2 if mapped else 0,
                        "initialized_from_symbol_match": 9 if mapped else 10,
                        "initialized_from_unknown": len(expected) - (11 if mapped else 10),
                    }
                    self.assertEqual(summary["embedding_init"], expected_summary)
                    metadata = json.loads(Path(summary["history_path"]).read_text())
                    self.assertEqual(metadata["embedding_init"], expected_summary)
                    self.assertEqual(metadata["model"]["gene_embedding_size"], target_identity.embedding_size)
                    trained, _ = load_model_checkpoint(summary["checkpoint"], device="cpu")
                    self.assertTrue(any(
                        not torch.equal(weight, self.source_state[name])
                        for name, weight in trained.state_dict().items() if name != "gene_embedding.weight"
                    ))
                    predictor = WANDPredictor(checkpoint=summary["checkpoint"], device="cpu")
                    result, scores = predictor.denoise_adata(slide, genes=["MOUSE:NATIVE0"], context_config=_context())
                    raw = result.layers["raw_counts"].toarray()
                    adjusted = result.layers["denoised_counts"].toarray()
                    self.assertTrue(np.isfinite(scores["C_exist"]).all())
                    self.assertTrue(np.isfinite(adjusted).all())
                    self.assertTrue(((adjusted >= 0) & (adjusted <= raw)).all())

    def test_external_vocabulary_mismatches_fail_before_slide_preparation(self):
        for mode, checkpoint in self.checkpoints.items():
            source = json.loads((checkpoint.parent / "source_genes.json").read_text())
            changes = ["reordered", "mode"]
            if mode == "ortholog_index":
                changes += ["other_species", "species_keys"]
            for change in changes:
                payload = json.loads(json.dumps(source))
                if change == "mode":
                    payload["mode"] = "canonical_index" if mode == "ortholog_index" else "ortholog_index"
                    payload["species_to_gene_id"] = {"human": dict(zip(payload["genes"], range(1, 13)))}
                elif change == "species_keys":
                    del payload["species_to_gene_id"]["mouse"]
                elif mode == "canonical_index":
                    payload["genes"].reverse()
                else:
                    species = ["mouse"] if change == "other_species" else ["human", "mouse"]
                    for name in species:
                        mapping = payload["species_to_gene_id"][name]
                        payload["species_to_gene_id"][name] = {gene: 13 - index for gene, index in mapping.items()}
                vocabulary = self.root / "external.json"
                vocabulary.write_text(json.dumps(payload))
                with self.subTest(mode=mode, change=change), mock.patch(
                    "wand.train.trainer.prepare_slide_supervision", side_effect=AssertionError("Prepared too early")
                ) as prepare:
                    with self.assertRaisesRegex(ValueError, r"adapt_vocabulary=True.*--adapt-vocabulary"):
                        train_from_anndata(
                            [_slide()], self.root / "invalid", init_checkpoint=checkpoint,
                            vocabulary=vocabulary,
                            species="human" if payload["mode"] == "ortholog_index" else None,
                            **{**self.options, "genes": ["G0"]},
                        )
                    prepare.assert_not_called()

    def test_external_vocabulary_copy_and_explicit_adaptation_preserve_embedding_identity(self):
        for mode, checkpoint in self.checkpoints.items():
            source_path = checkpoint.parent / "source_genes.json"
            source_identity = GeneIdentityStore.from_json(
                source_path, species="human" if mode == "ortholog_index" else None
            )
            for adapting in (False, True):
                payload = json.loads(source_path.read_text())
                if adapting:
                    if mode == "canonical_index":
                        payload["genes"].reverse()
                    else:
                        for name, mapping in payload["species_to_gene_id"].items():
                            payload["species_to_gene_id"][name] = {gene: 13 - index for gene, index in mapping.items()}
                vocabulary = self.root / "external.json"
                vocabulary.write_text(json.dumps(payload, indent=2))
                identity = GeneIdentityStore.from_json(
                    vocabulary, species="human" if mode == "ortholog_index" else None
                )

                def checked_fit(model, batches, **kwargs):
                    for gene, index in identity.gene_to_id.items():
                        torch.testing.assert_close(
                            model.gene_embedding.weight[index],
                            self.source_state["gene_embedding.weight"][source_identity.encode(gene)],
                            rtol=0, atol=0,
                        )
                    for name, weight in model.state_dict().items():
                        if name != "gene_embedding.weight":
                            torch.testing.assert_close(weight, self.source_state[name], rtol=0, atol=0)
                    return fit_batches(model, batches, **kwargs)

                with self.subTest(mode=mode, adapting=adapting), mock.patch(
                    "wand.train.trainer.fit_batches", side_effect=checked_fit
                ) as fit:
                    summary = train_from_anndata(
                        [_slide()], self.root / f"external_{mode}_{adapting}",
                        init_checkpoint=checkpoint, vocabulary=vocabulary, adapt_vocabulary=adapting,
                        species="human" if mode == "ortholog_index" else None,
                        source_species="human" if adapting and mode == "ortholog_index" else None,
                        **{**self.options, "genes": ["G0"]},
                    )
                    fit.assert_called_once()
                    self.assertTrue(Path(summary["checkpoint"]).is_file())
                    self.assertTrue(np.isfinite(summary["history"][0]["mean_loss"]))

    def test_map_path_enables_adaptation_and_cli_flags_save_native_checkpoint(self):
        slide = self.native_slide()
        mapping, path, config = self.root / "map.tsv", self.root / "native.h5ad", self.root / "train.json"
        mapping.write_text("native_id\thuman_symbol\nnative0\tG0\n")
        slide.write_h5ad(path)
        config.write_text(json.dumps({
            "context": _context().to_dict(), "supervision": _supervision().to_dict(),
            "train": self.options["train_config"].to_dict(),
        }))
        summary = train_from_anndata(
            [slide], self.root / "map_only", init_checkpoint=self.checkpoints["ortholog_index"],
            ortholog_map=mapping, source_species="human", **self.options,
        )
        self.assertEqual(summary["embedding_init"]["initialized_from_ortholog_map"], 1)
        self.assertEqual(
            GeneIdentityStore.from_json(summary["vocabulary"]).encode("MOUSE:NATIVE0"),
            GeneIdentityStore.canonical_index(slide.var_names).encode("MOUSE:NATIVE0"),
        )
        for with_map in (True, False):
            output = self.root / f"cli_adapt_{with_map}"
            with contextlib.redirect_stdout(io.StringIO()):
                train_main([
                    "--input", str(path), "--output-dir", str(output), "--config", str(config),
                    "--init-checkpoint", str(self.checkpoints["ortholog_index"]), "--adapt-vocabulary",
                    "--source-species", "human", "--genes", "MOUSE:NATIVE0",
                    "--domain-column", "domain", "--allow-uncertified",
                    *(["--ortholog-map", str(mapping)] if with_map else []),
                ])
            metadata = json.loads((output / "training_history.json").read_text())
            expected = {**summary["embedding_init"], "initialized_from_ortholog_map": int(with_map), "initialized_from_unknown": 1 if with_map else 2}
            self.assertEqual(metadata["embedding_init"], expected)
            predictor = WANDPredictor(checkpoint=output / "model.pt", device="cpu")
            result, _ = predictor.denoise_adata(slide, genes=["MOUSE:NATIVE0"], context_config=_context())
            self.assertTrue(np.isfinite(result.layers["denoised_counts"].data).all())

    def test_adaptation_errors_precede_slide_preparation_and_legacy_size_check_remains(self):
        for options in ({"adapt_vocabulary": True}, {"ortholog_map": {}}, {"source_species": "human"}):
            with self.subTest(options=options), mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
                with self.assertRaisesRegex(ValueError, r"^adapt_vocabulary, ortholog_map, and source_species require init_checkpoint\.$"):
                    train_from_anndata([self.native_slide()], self.root / "invalid", **options)
                prepare.assert_not_called()
        for options, message in (
            ({"source_species": "rat"}, "source_species must be 'human' or 'mouse'"),
            ({"source_species": "human"}, "source_species requires adapt_vocabulary or ortholog_map"),
            ({"adapt_vocabulary": True, "species": "human"}, "ortholog_index vocabulary"),
            ({"adapt_vocabulary": True, "init_checkpoint": self.checkpoints["ortholog_index"]}, "species.*required"),
        ):
            with self.subTest(options=options), mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
                with self.assertRaisesRegex(ValueError, message):
                    train_from_anndata([self.native_slide()], self.root / "invalid", **{"init_checkpoint": self.checkpoints["canonical_index"], **options})
                prepare.assert_not_called()
        vocabulary = self.root / "wrong_size.json"
        vocabulary.write_text(json.dumps({"mode": "canonical_index", "genes": ["NEW"], "embedding_size": 2}))
        with mock.patch("wand.train.trainer.prepare_slide_supervision") as prepare:
            with self.assertRaisesRegex(ValueError, "Vocabulary embedding_size must match the initial checkpoint"):
                train_from_anndata(
                    [self.native_slide()], self.root / "invalid", vocabulary=vocabulary,
                    init_checkpoint=self.checkpoints["canonical_index"], **self.options,
                )
            prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
