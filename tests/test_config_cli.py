import contextlib
import io
import json
import logging
import tempfile
import unittest
from unittest import mock
from dataclasses import replace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import torch
import torch.nn.functional as F

from wand import (
    AdjustmentConfig,
    ContextConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    SupervisionConfig,
    TrainConfig,
    __version__,
    save_context_map,
)
from wand.cli import (
    _configure_cli_logging, evaluate_main, run_inference, infer_main, ortholog_vocab_main, train_main,
)
from wand.data import build_niche_cache, rank_context_genes, select_context_genes
from wand.inference import (
    WANDPredictor,
    adjust_counts,
    build_adjusted_adata,
    combine_niche_support,
    load_context_map,
)
from wand.model import build_model, load_model_checkpoint, save_model_checkpoint
from wand.train import (
    SlidePermutationContext,
    assign_spot_labels,
    certify_primary_source_evidence,
    conditional_source_evidence,
    fit_batches,
    compute_multitask_loss,
    source_spot_maps,
)


def _small_model_config():
    return ModelConfig(
        hidden_dim=16,
        gene_dim=8,
        transformer_layers=1,
        dropout=0.0,
        gene_embedding_size=16,
        axial_hidden_dim=8,
        axial_heads=2,
        role_capacity=2,
        axial_ffn_dropout=0.0,
    )


def _spatial_adata():
    rng = np.random.default_rng(31)
    coords = np.stack(np.meshgrid(np.arange(4), np.arange(3)), axis=-1).reshape(-1, 2)
    genes = [f"G{i}" for i in range(8)]
    counts = rng.poisson(4.0, size=(len(coords), len(genes))).astype(np.float32)
    source = ad.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=[f"s{i}" for i in range(len(coords))]),
        var=pd.DataFrame(index=genes),
    )
    source.obsm["spatial"] = coords.astype(np.float32)
    source.layers["counts"] = source.X * 2.0
    source.layers["raw_counts"] = source.X.copy()
    return source


def _training_batch():
    rng = np.random.default_rng(29)
    labels = np.arange(4)
    return {
        "context_features": rng.normal(size=(4, 5, 4, 7)),
        "context_gene_ids": np.tile([1, 2, 3, 4], (4, 1)),
        "target_gene_id": np.full(4, 5),
        "context_mask": np.ones((4, 4), dtype=bool),
        "context_role_ids": np.tile([1, 1, 2, 2], (4, 1)),
        "label_class": labels,
        "sample_weight": np.ones(4),
        "binary_mask": (labels != 3).astype(float),
        "exist_target": (labels == 0).astype(float),
        "hard_target": (labels == 2).astype(float),
        "support_mask": np.ones(4),
        "local_support_target": (labels == 0).astype(float),
        "meso_support_target": (labels == 0).astype(float),
    }


class ConfigSerializationTests(unittest.TestCase):
    def test_all_config_round_trips(self):
        configs = (
            ModelConfig(),
            ContextConfig(),
            SupervisionConfig(),
            LossConfig(),
            TrainConfig(),
            TrainConfig(grad_clip_norm=0.5, checkpoint_every=2),
            AdjustmentConfig(),
            InferenceConfig(),
            InferenceConfig(
                batch_size=7,
                context=ContextConfig(per_role=3, ring_ks=(1, 2, 3, 4)),
                adjustment=AdjustmentConfig(exist_weight=1.0, local_weight=0.0, meso_weight=0.0),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            for index, config in enumerate(configs):
                with self.subTest(config=type(config).__name__, index=index):
                    cls = type(config)
                    self.assertEqual(cls.from_dict(config.to_dict()), config)
                    path = Path(directory) / f"config_{index}.json"
                    config.to_json(path)
                    self.assertEqual(cls.from_json(path), config)
                    self.assertEqual(cls.from_dict(json.loads(path.read_text())), config)

    def test_extra_keys_tuple_fields_and_nested_defaults(self):
        model = ModelConfig.from_dict(
            {"num_heads": 2, "role_capacity": 6, "gene_vocabulary": "vocab.json", "context_gene_count": 8}
        )
        self.assertEqual(model.num_heads, 2)
        self.assertEqual(model.role_capacity, 6)
        self.assertNotIn("gene_vocabulary", model.to_dict())
        self.assertEqual(ContextConfig.from_dict({"ring_ks": [1, 2, 4, 8]}).ring_ks, (1, 2, 4, 8))
        self.assertEqual(LossConfig.from_dict({"class_weights": [1, 2, 3, 4]}).class_weights, (1.0, 2.0, 3.0, 4.0))
        with self.assertRaises(ValueError):
            LossConfig.from_dict({"class_weights": [1, 2, 3]})
        nested = InferenceConfig.from_dict({"context": {"per_role": 2}, "adjustment": {"exist_weight": 0.8}})
        self.assertIsInstance(nested.context, ContextConfig)
        self.assertIsInstance(nested.adjustment, AdjustmentConfig)
        self.assertEqual(nested.context.per_role, 2)
        self.assertEqual(nested.adjustment.exist_weight, 0.8)
        first, second = InferenceConfig(), InferenceConfig()
        self.assertIsNot(first.context, second.context)
        self.assertIsNot(first.adjustment, second.adjustment)

    def test_shipped_json_files_match_defaults(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        infer_data = json.loads((root / "inference.json").read_text())
        self.assertEqual(InferenceConfig.from_json(root / "inference.json"), InferenceConfig())
        self.assertNotIn("context", infer_data)
        self.assertNotIn("adjustment", infer_data)
        training = json.loads((root / "train.json").read_text())
        self.assertEqual(set(training), {"train"})
        self.assertEqual(TrainConfig.from_dict(training["train"]), TrainConfig())

    def test_practical_execution_defaults(self):
        training = TrainConfig()
        self.assertEqual(training.epochs, 20)
        self.assertEqual(training.lr_schedule, "cosine")
        self.assertEqual(training.grad_clip_norm, 1.0)
        self.assertTrue(training.use_amp)
        self.assertEqual(training.seed, 42)
        self.assertEqual(training.device, "auto")
        self.assertIsNone(training.threads)
        inference = InferenceConfig()
        self.assertEqual(inference.device, "auto")
        self.assertIsNone(inference.threads)
        self.assertEqual(inference.matrix_layer, "X")
        self.assertIsNone(inference.context_layer)
        self.assertEqual(inference.batch_size, 256)

    def test_model_config_build_and_strict_checkpoint_round_trip(self):
        torch.set_num_threads(2)
        config = _small_model_config()
        torch.manual_seed(17)
        configured = build_model(config, device="cpu").eval()
        torch.manual_seed(17)
        mapping = build_model(config.to_dict(), device="cpu").eval()
        self.assertEqual(set(configured.state_dict()), set(mapping.state_dict()))
        for key, value in configured.state_dict().items():
            torch.testing.assert_close(value, mapping.state_dict()[key], rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_model_checkpoint(path, configured, config, completed_epoch=2)
            recovered, payload = load_model_checkpoint(path, device="cpu")
            self.assertEqual(ModelConfig.from_dict(payload["config"]), config)
            self.assertEqual(payload["completed_epoch"], 2)
            for key, value in configured.state_dict().items():
                torch.testing.assert_close(value, recovered.state_dict()[key], rtol=0, atol=0)


class ConfigEffectTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_context_configuration_and_explicit_overrides(self):
        source = _spatial_adata()
        config = ContextConfig(
            context_gene_count=2, per_role=0, neighbors=3, tau=1.5,
            min_detection=0.1, max_candidates=6, chunk_size=1,
            ring_ks=(1, 2, 3, 4), distance_multiplier=0.01,
        )
        contexts, roles = select_context_genes(source, ["G0"], matrix_layer="X", config=config)
        self.assertEqual((contexts["G0"], roles["G0"]), ((), ()))
        selected = select_context_genes(source, ["G0"], matrix_layer="X", config=config, per_role=1)
        explicit = select_context_genes(
            source, ["G0"], matrix_layer="X", per_role=1, neighbors=3, tau=1.5,
            min_detection=0.1, max_candidates=6, chunk_size=1,
        )
        self.assertEqual(selected, explicit)
        self.assertGreater(len(selected[0]["G0"]), 0)
        genes = ["T", "S", "C", "B1", "B2", "B3", "B4"]
        effects = np.asarray([1.0, 0.9, -0.9, 0.01, -0.01, 0.02, -0.02])
        self.assertEqual(rank_context_genes("T", genes, effects, effects, config=config), ((), ()))
        self.assertGreater(len(rank_context_genes("T", genes, effects, effects, config=config, per_role=1)[0]), 0)

        cache = build_niche_cache(source.X, source.var_names, source.obsm["spatial"], config=config)
        self.assertEqual(cache.context_gene_count, 2)
        self.assertTrue((cache.context_scale_mean[:, 1:] == 0.0).all())
        overridden = build_niche_cache(
            source.X, source.var_names, source.obsm["spatial"], config=config,
            context_gene_count=3, ring_ks=(1, 2, 3, 4), distance_multiplier=4.5,
        )
        self.assertEqual(overridden.context_gene_count, 3)
        self.assertTrue((overridden.context_scale_mean[:, 1:] > 0.0).any())
        defaults = build_niche_cache(source.X, source.var_names, source.obsm["spatial"])
        configured = build_niche_cache(source.X, source.var_names, source.obsm["spatial"], config=ContextConfig())
        for field in ("context_scale_mean", "context_scale_detect", "context_scale_std"):
            np.testing.assert_array_equal(getattr(defaults, field), getattr(configured, field))

    def test_supervision_alpha_consensus_and_explicit_overrides(self):
        evidence = pd.DataFrame({
            "delta_mean": [1.0], "delta_prevalence": [0.0],
            "p_amount": [0.1], "p_prevalence": [0.9], "p_join": [0.9],
        })
        config = SupervisionConfig(alpha=0.2, global_source_fraction=0.5, local_structure_fraction=1.0)
        self.assertFalse(certify_primary_source_evidence(evidence)["source_certified_primary"].iloc[0])
        self.assertTrue(certify_primary_source_evidence(evidence, config=config)["source_certified_primary"].iloc[0])
        self.assertFalse(certify_primary_source_evidence(evidence, config=config, alpha=0.01)["source_certified_primary"].iloc[0])
        primary = pd.DataFrame({"K": [2], "domain": ["a"], "source_certified_primary": [True]})
        conditional = pd.DataFrame(columns=["K", "domain", "source_certified_conditional"])
        local = pd.DataFrame({"K": [2], "domain": ["b"], "local_ring_source_certified": [True]})
        labels = {2: np.asarray(["a", "b"]), 3: np.asarray(["a", "b"])}
        default = source_spot_maps(primary, conditional, local, labels, 2)
        custom = source_spot_maps(primary, conditional, local, labels, 2, config=config)
        self.assertEqual(default["global_source"].tolist(), [False, False])
        self.assertEqual(custom["global_source"].tolist(), [True, False])
        self.assertEqual(default["local_structure"].tolist(), [False, True])
        self.assertEqual(custom["local_structure"].tolist(), [False, False])
        override = source_spot_maps(primary, conditional, local, labels, 2, config=config, global_source_fraction=1.0, local_structure_fraction=0.5)
        self.assertEqual(override["global_source"].tolist(), [False, False])
        self.assertEqual(override["local_structure"].tolist(), [False, True])

    def test_conditional_evidence_uses_configured_domain_size(self):
        labels = {3: np.asarray(["A"] * 4 + ["B"] * 4 + ["C"] * 4)}
        expression = np.asarray([10.0] * 4 + [5.0] * 4 + [0.0] * 4)
        rng = np.random.default_rng(17)
        context = SlidePermutationContext(np.arange(12), np.stack([rng.permutation(12) for _ in range(99)]))
        primary = pd.DataFrame({
            "slide_id": ["slide"] * 3, "gene_id": ["G"] * 3, "K": [3] * 3,
            "domain": ["A", "B", "C"], "source_certified_primary": [True, False, False],
            "p_join": [0.001, 0.001, 0.9],
        })
        kwargs = dict(slide_id="slide", gene_id="G")
        self.assertTrue(conditional_source_evidence(expression, labels, context, primary, **kwargs).empty)
        config = SupervisionConfig(alpha=0.2, min_domain_spots=3)
        custom = conditional_source_evidence(expression, labels, context, primary, config=config, **kwargs)
        explicit = conditional_source_evidence(expression, labels, context, primary, alpha=0.2, min_domain_spots=3, **kwargs)
        pd.testing.assert_frame_equal(custom, explicit)
        self.assertEqual(set(custom["domain"]), {"B", "C"})
        self.assertTrue(conditional_source_evidence(expression, labels, context, primary, config=config, min_domain_spots=5, **kwargs).empty)

    def test_spot_label_topology_parameters_take_effect(self):
        kwargs = dict(
            routes={"global_source": np.asarray([True, False, False, False, False]), "local_structure": np.asarray([False, True, True, True, False])},
            expression=np.asarray([3.0, 0.8, 0.8, 0.8, 0.1]),
            local_expression=np.asarray([0.1, 0.8, 0.8, 0.8, 0.1]),
            meso_expression=np.asarray([0.1, 0.8, 0.8, 0.8, 0.1]),
            active_tissue=np.ones(5, dtype=bool), edges=np.asarray([[0, 1], [1, 2], [2, 3], [3, 4]]),
            q_low=0.5, q_mid=1.5, q_hi=2.5,
        )
        default = assign_spot_labels(**kwargs)
        custom = assign_spot_labels(**kwargs, config=SupervisionConfig(min_component_size=5))
        self.assertEqual(default["label"].tolist(), ["positive"] * 4 + ["negative"])
        self.assertEqual(custom["label"].tolist(), ["positive", "candidate", "candidate", "candidate", "negative"])
        pd.testing.assert_frame_equal(default, assign_spot_labels(**kwargs, config=SupervisionConfig(min_component_size=5), min_component_size=3))
        kwargs["routes"]["local_structure"][:] = False
        kwargs["local_expression"] = np.full(5, 0.1)
        kwargs["meso_expression"] = np.asarray([0.1, 2.0, 2.0, 2.0, 0.1])
        halo = assign_spot_labels(**kwargs, config=SupervisionConfig(max_halo_graph_distance=1))
        self.assertEqual(halo["hard_target"].tolist(), [1, 1, 0, 0, 0])
        expanded = assign_spot_labels(**kwargs, config=SupervisionConfig(max_halo_graph_distance=1), max_halo_graph_distance=3)
        self.assertEqual(expanded["hard_target"].tolist(), [1, 1, 1, 1, 0])

    def test_loss_weights_masks_and_default_numerical_parity(self):
        logits = torch.tensor([[0.5, -0.1, 0.2, 0.0], [0.1, 0.4, 0.0, 0.2], [-0.1, 0.0, 0.8, 0.1], [0.1, 0.2, 0.3, 0.4]])
        out = {
            "class_logits": logits,
            "C_exist": torch.tensor([0.8, 0.2, 0.3, 0.5]),
            "P_hard_negative": torch.tensor([0.2, 0.3, 0.8, 0.6]),
            "uncertainty": torch.tensor([0.1, 0.2, 0.4, 0.7]),
            "C_local": torch.tensor([0.9, 0.3, 0.2, 0.5]),
            "C_meso": torch.tensor([0.6, 0.1, 0.4, 0.5]),
        }
        batch = {key: torch.as_tensor(value) for key, value in _training_batch().items()}
        batch["binary_mask"] = torch.tensor([1.0, 1.0, 0.0, 0.0])
        total, parts = compute_multitask_loss(out, batch)
        expected_default = parts["class_ce"] + 0.7 * parts["exist_bce"] + 0.7 * parts["hard_bce"] + 0.15 * parts["uncertainty_bce"] + 0.2 * (0.5 * (parts["local_bce"] + parts["meso_bce"]))
        torch.testing.assert_close(total, expected_default, rtol=0, atol=0)
        configured, configured_parts = compute_multitask_loss(out, batch, config=LossConfig())
        torch.testing.assert_close(total, configured, rtol=0, atol=0)
        for key in parts:
            torch.testing.assert_close(parts[key], configured_parts[key], rtol=0, atol=0)
        config = LossConfig(class_weights=(1.0, 2.0, 3.0, 4.0), exist_weight=0.3, hard_weight=0.9, uncertainty_weight=0.2, local_meso_weight=0.6, local_weight=0.25, meso_weight=0.75, hard_supervision_all_labeled=False)
        custom, components = compute_multitask_loss(out, batch, config=config)
        expected_ce = F.cross_entropy(logits, batch["label_class"], weight=torch.tensor(config.class_weights), reduction="none").mean()
        torch.testing.assert_close(components["class_ce"], expected_ce, rtol=0, atol=0)
        expected = expected_ce + 0.3 * components["exist_bce"] + 0.9 * components["hard_bce"] + 0.2 * components["uncertainty_bce"] + 0.6 * (0.25 * components["local_bce"] + 0.75 * components["meso_bce"])
        torch.testing.assert_close(custom, expected, rtol=0, atol=0)
        self.assertNotEqual(custom.item(), total.item())
        _, override = compute_multitask_loss(out, batch, config=config, hard_supervision_all_labeled=True)
        _, explicit = compute_multitask_loss(out, batch, config=replace(config, hard_supervision_all_labeled=True))
        torch.testing.assert_close(override["hard_bce"], explicit["hard_bce"], rtol=0, atol=0)
        self.assertNotEqual(override["hard_bce"].item(), components["hard_bce"].item())

    def test_training_config_matches_explicit_options_and_overrides(self):
        torch.manual_seed(43)
        model = build_model(_small_model_config(), device="cpu")
        explicit_model = build_model(_small_model_config(), device="cpu")
        explicit_model.load_state_dict(model.state_dict())
        config = TrainConfig(epochs=2, learning_rate=0.002, weight_decay=0.03, lr_schedule="cosine", min_lr_ratio=0.2, seed=19, device="cpu")
        loss_config = LossConfig(exist_weight=0.2, local_weight=0.25, meso_weight=0.75)
        batch = _training_batch()
        inputs = {
            "context_features": torch.as_tensor(batch["context_features"], dtype=torch.float32),
            "context_gene_ids": torch.as_tensor(batch["context_gene_ids"], dtype=torch.long),
            "target_gene_id": torch.as_tensor(batch["target_gene_id"], dtype=torch.long),
            "context_mask": torch.as_tensor(batch["context_mask"], dtype=torch.bool),
            "context_role_ids": torch.as_tensor(batch["context_role_ids"], dtype=torch.long),
        }
        targets = {key: torch.as_tensor(value) for key, value in batch.items()}
        with torch.no_grad():
            initial_outputs = model(**inputs)
            initial_loss, _ = compute_multitask_loss(initial_outputs, targets, config=loss_config)
            default_loss, _ = compute_multitask_loss(initial_outputs, targets)
        self.assertNotEqual(initial_loss.item(), default_loss.item())
        history = fit_batches(model, [batch], config=config, loss_config=loss_config)
        expected = fit_batches(explicit_model, [batch], epochs=2, learning_rate=0.002, weight_decay=0.03, lr_schedule="cosine", min_lr_ratio=0.2, seed=19, device="cpu", loss_config=loss_config)
        self.assertEqual(history, expected)
        self.assertEqual(history[0]["mean_loss"], initial_loss.item())
        self.assertEqual(len(history), 2)
        self.assertGreater(history[0]["lr"], history[1]["lr"])
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, explicit_model.state_dict()[name], rtol=0, atol=0)
        overridden = fit_batches(build_model(_small_model_config(), device="cpu"), [batch], config=config, epochs=1, learning_rate=0.001, lr_schedule="constant")
        self.assertEqual(len(overridden), 1)
        self.assertEqual(overridden[0]["lr"], 0.001)

    def test_adjustment_config_flows_through_expression_export(self):
        exist, local, meso = torch.tensor([0.2]), torch.tensor([0.4]), torch.tensor([0.8])
        torch.testing.assert_close(combine_niche_support(exist, local, meso), 0.5 * exist + 0.25 * local + 0.25 * meso, rtol=0, atol=0)
        config = AdjustmentConfig(exist_weight=0.0, local_weight=0.0, meso_weight=1.0)
        torch.testing.assert_close(combine_niche_support(exist, local, meso, config=config), meso, rtol=0, atol=0)
        result = adjust_counts(raw_counts=torch.tensor([10.0]), c_exist=exist, c_local=local, c_meso=meso, p_hard_negative=torch.ones(1), p_negative=torch.zeros(1), config=config)
        torch.testing.assert_close(result, torch.tensor([8.0]), rtol=0, atol=0)
        source = _spatial_adata()
        scores = {key: np.full((source.n_obs, 1), value, dtype=np.float32) for key, value in {"C_exist": 0.2, "C_local": 0.4, "C_meso": 0.8, "P_hard_negative": 1.0, "P_negative": 0.0}.items()}
        default = build_adjusted_adata(source, genes=["G0"], niche_outputs=scores)
        custom = build_adjusted_adata(source, genes=["G0"], niche_outputs=scores, adjustment_config=config)
        self.assertTrue((custom.layers["denoised_counts"].toarray() > default.layers["denoised_counts"].toarray()).any())

    def test_context_csv_round_trip(self):
        contexts = {"G0": ("G1", "G2"), "G3": ("G4",), "G5": ()}
        roles = {"G0": (1, 2), "G3": (2,), "G5": ()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.csv"
            save_context_map(path, "slide", contexts, roles)
            self.assertEqual(load_context_map(path, "slide", list(contexts)), (contexts, roles))
            frame = pd.read_csv(path)
            self.assertEqual(list(frame.columns), ["slide_id", "target_gene", "context_gene", "context_role"])
            self.assertEqual(frame["context_role"].tolist(), ["correlation", "contrast", "contrast"])
            with self.assertRaisesRegex(KeyError, "slide_id"):
                load_context_map(path, "wrong_slide", list(contexts))
            save_context_map(path, "slide", {"G5": ()}, {"G5": ()})
            self.assertEqual(load_context_map(path, "slide", ["G5"]), ({"G5": ()}, {"G5": ()}))

    def test_load_context_map_accepts_role_names_case_insensitively(self):
        role_names = (
            "correlation", "contrast", "CoRrElAtIoN", "CONTRAST",
        )
        context_genes = tuple(f"G{index + 1}" for index in range(len(role_names)))
        contexts = {"G0": context_genes}
        roles = {"G0": (1, 2, 1, 2)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "contexts.csv"
            pd.DataFrame({
                "slide_id": ["slide"] * len(role_names),
                "target_gene": ["G0"] * len(role_names),
                "context_gene": context_genes,
                "context_role": role_names,
            }).to_csv(path, index=False)
            loaded_contexts, loaded_roles = load_context_map(path, "slide", ["G0"])
            self.assertEqual((loaded_contexts, loaded_roles), (contexts, roles))
            save_context_map(path, "slide", loaded_contexts, loaded_roles)
            self.assertEqual(
                pd.read_csv(path)["context_role"].tolist(),
                ["correlation", "contrast"] * 2,
            )
            self.assertEqual(load_context_map(path, "slide", ["G0"]), (contexts, roles))


class ConfigCLITests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = _spatial_adata()
        self.input_path = self.root / "slide.h5ad"
        self.source.write_h5ad(self.input_path)
        vocabulary = self.root / "vocab.json"
        vocabulary.write_text(json.dumps({"mode": "canonical_index", "genes": self.source.var_names.tolist(), "embedding_size": 16}))
        config = _small_model_config().to_dict()
        config.update({"context_gene_count": 4, "gene_vocabulary": vocabulary.name})
        torch.manual_seed(7)
        self.checkpoint = save_model_checkpoint(self.root / "model.pt", build_model(config, device="cpu"), config)

    def _base_args(self, output):
        return ["--input", str(self.input_path), "--checkpoint", str(self.checkpoint), "--output-dir", str(self.root / output), "--device", "cpu"]

    def test_cli_version_flags(self):
        for entrypoint in (train_main, infer_main, evaluate_main, ortholog_vocab_main):
            for flag in ("--version", "-V"):
                with self.subTest(entrypoint=entrypoint.__name__, flag=flag):
                    stdout = io.StringIO()
                    with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as error:
                        entrypoint([flag])
                    self.assertEqual(error.exception.code, 0)
                    self.assertIn(__version__, stdout.getvalue())

    def test_cli_logging_configures_only_an_unconfigured_root(self):
        for handlers in ([], [object()]):
            with self.subTest(configured=bool(handlers)):
                root = mock.Mock(handlers=handlers)
                with mock.patch("wand.cli.logging.getLogger", return_value=root), mock.patch("wand.cli.logging.basicConfig") as configure:
                    _configure_cli_logging()
                if handlers:
                    configure.assert_not_called()
                else:
                    configure.assert_called_once_with(
                        level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    )
        for entrypoint in (infer_main, train_main, evaluate_main):
            with self.subTest(entrypoint=entrypoint.__name__):
                with mock.patch("wand.cli._configure_cli_logging") as configure, contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        entrypoint(["--help"])
                self.assertEqual(error.exception.code, 0)
                configure.assert_called_once_with()

    def test_train_flags_override_json_and_preserve_stdout_json(self):
        path = self.root / "train.json"
        path.write_text(json.dumps({"train": {"grad_clip_norm": 2.0, "checkpoint_every": 5}}))
        summary = {"checkpoint": "model.pt", "vocabulary": "gene_vocabulary.json", "n_samples": 12, "trained_genes": ["G0"]}
        base = ["--input", str(self.input_path), "--output-dir", str(self.root / "train"), "--config", str(path)]
        for extra, expected in (([], (2.0, 5)), (["--grad-clip-norm", "0.25", "--checkpoint-every", "1"], (0.25, 1))):
            with self.subTest(extra=extra):
                stdout = io.StringIO()
                with mock.patch("wand.cli.train_from_anndata", return_value=summary) as train, contextlib.redirect_stdout(stdout):
                    train_main(base + extra)
                training = train.call_args.kwargs["train_config"]
                self.assertEqual((training.grad_clip_norm, training.checkpoint_every), expected)
                self.assertEqual(json.loads(stdout.getvalue()), summary)

    def test_train_amp_flags_override_json_and_omission_inherits_defaults(self):
        path = self.root / "amp.json"
        summary = {"checkpoint": "model.pt", "vocabulary": "gene_vocabulary.json", "n_samples": 12, "trained_genes": ["G0"]}
        base = ["--input", str(self.input_path), "--output-dir", str(self.root / "amp"), "--device", "cpu", "--epochs", "1"]
        for configured, flags, expected in (
            (True, ["--no-amp"], False),
            (False, ["--amp"], True),
            (True, [], True),
            (False, [], False),
            (None, [], True),
        ):
            with self.subTest(configured=configured, flags=flags):
                path.write_text(json.dumps({"train": {"use_amp": configured}}))
                config_flags = ["--config", str(path)] if configured is not None else []
                with mock.patch("wand.cli.train_from_anndata", return_value=summary) as train, contextlib.redirect_stdout(io.StringIO()):
                    train_main(base + config_flags + flags)
                self.assertIs(train.call_args.kwargs["train_config"].use_amp, expected)

    def test_train_species_parsing_preserves_single_species_and_input_order(self):
        """Pass the legacy string or an ordered species list to the training API."""
        summary = {"checkpoint": "model.pt", "vocabulary": "vocab.json", "n_samples": 1, "trained_genes": ["G0"]}
        base = ["--input", str(self.input_path), str(self.input_path), "--output-dir", str(self.root / "species")]
        for tokens, expected in (
            ([], None), (["human"], "human"), (["mouse"], "mouse"),
            (["human", "mouse"], ["human", "mouse"]),
            (["human,mouse"], ["human", "mouse"]),
            (["mouse,human"], ["mouse", "human"]),
        ):
            with self.subTest(tokens=tokens):
                flags = ["--species", *tokens] if tokens else []
                with mock.patch("wand.cli.train_from_anndata", return_value=summary) as train, contextlib.redirect_stdout(io.StringIO()):
                    train_main(base + flags)
                self.assertEqual(train.call_args.kwargs["species"], expected)

    def test_train_species_rejects_invalid_names_and_counts_before_loading_slides(self):
        """Report malformed species options as CLI errors without input I/O."""
        base = ["--input", "one.h5ad", "two.h5ad", "--output-dir", "outputs"]
        for tokens in (["rat"], ["human,rat"], ["human", "mouse", "human"], ["human,"], ["Human"], []):
            with self.subTest(tokens=tokens), mock.patch("wand.cli.ad.read_h5ad") as read:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    train_main(base + ["--species", *tokens])
                self.assertEqual(error.exception.code, 2)
                read.assert_not_called()

    def test_predictor_default_auto_device_falls_back_to_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            predictor = WANDPredictor(checkpoint=self.checkpoint)
        self.assertEqual(predictor.device, torch.device("cpu"))
        self.assertEqual(next(predictor.model.parameters()).device, torch.device("cpu"))

    def test_inference_none_threads_leaves_runtime_threads_unchanged(self):
        config = InferenceConfig(device="cpu", threads=None, context=ContextConfig(per_role=1))
        for selected_config in (None, config):
            with self.subTest(config=selected_config), mock.patch("torch.set_num_threads") as set_threads:
                run_inference(
                    input_path=self.input_path, checkpoint=self.checkpoint, genes=["G0"],
                    output_dir=self.root / "none_threads", config=selected_config,
                    matrix_layer="X", device="cpu", per_role=1,
                )
            set_threads.assert_not_called()
        config_path = self.root / "none_threads.json"
        config.to_json(config_path)
        with mock.patch("torch.set_num_threads") as set_threads:
            infer_main(self._base_args("cli_none_threads") + ["--config", str(config_path), "--genes", "G0"])
        set_threads.assert_not_called()

    def test_inference_rejects_nonpositive_threads(self):
        for value in (0, -1):
            for options in ({"threads": value}, {"config": InferenceConfig(device="cpu", threads=value)}):
                with self.subTest(value=value, options=options), mock.patch("torch.set_num_threads") as set_threads:
                    with self.assertRaisesRegex(ValueError, "threads"):
                        run_inference(
                            input_path=self.input_path, checkpoint=self.checkpoint, genes=["G0"],
                            output_dir=self.root / "invalid_threads", device="cpu", **options,
                        )
                set_threads.assert_not_called()

    def test_save_context_map_skips_zero_target_genes_from_target_layer(self):
        for all_zero in (False, True):
            with self.subTest(all_zero=all_zero):
                counts = self.source.X.toarray()
                zero_indices = np.arange(self.source.n_vars) if all_zero else np.array([1, 3])
                counts[:, zero_indices] = 0
                self.source.X = sparse.csr_matrix(counts)
                self.source.write_h5ad(self.input_path)
                contexts_path = self.root / f"contexts_{all_zero}.csv"
                output = self.root / f"zero_{all_zero}"
                with mock.patch("wand.cli.select_context_genes", wraps=select_context_genes) as select:
                    with mock.patch.object(WANDPredictor, "build_niche_cache", side_effect=AssertionError("Unexpected cache")) if all_zero else contextlib.nullcontext():
                        generated = run_inference(
                            input_path=self.input_path, checkpoint=self.checkpoint, all_genes=True,
                            output_dir=output, matrix_layer="X", context_layer="counts",
                            per_role=1, save_context_map=contexts_path, device="cpu",
                        )
                if all_zero:
                    select.assert_not_called()
                else:
                    self.assertEqual(select.call_args.args[1], ["G0", "G2", "G4", "G5", "G6", "G7"])
                contexts, roles = load_context_map(contexts_path, self.input_path.stem, self.source.var_names.tolist())
                for index in zero_indices:
                    self.assertEqual((contexts[f"G{index}"], roles[f"G{index}"]), ((), ()))
                self.assertEqual(generated.var_names.tolist(), self.source.var_names.tolist())
                np.testing.assert_array_equal(generated.layers["denoised_counts"][:, zero_indices].toarray(), 0)
                saved = ad.read_h5ad(output / "WAND.h5ad")
                self.assertEqual(set(saved.layers), set(generated.layers))
                with np.load(output / "scores.npz") as scores:
                    for values in scores.values():
                        self.assertEqual(values.shape, self.source.shape)
                        np.testing.assert_array_equal(values[:, zero_indices], 0)

    def test_infer_config_genes_file_save_reload_and_evaluate_cli(self):
        genes_file = self.root / "genes.txt"
        genes_file.write_text("# target list\n\n G1 \nG0\n# ignored\n")
        config = InferenceConfig(
            matrix_layer="counts", context_layer="X", device="cpu", batch_size=3, threads=2,
            context=ContextConfig(context_gene_count=99, per_role=1, ring_ks=(1, 2, 3, 4)),
            adjustment=AdjustmentConfig(exist_weight=1.0, local_weight=0.0, meso_weight=0.0),
        )
        config_path, context_path = self.root / "inference.json", self.root / "contexts.csv"
        config.to_json(config_path)
        infer_main(self._base_args("first") + ["--config", str(config_path), "--genes-file", str(genes_file), "--save-context-map", str(context_path)])
        generated = ad.read_h5ad(self.root / "first" / "WAND.h5ad")
        self.assertEqual(generated.var_names.tolist(), ["G1", "G0"])
        np.testing.assert_array_equal(generated.layers["raw_counts"].toarray(), self.source.layers["counts"][:, [1, 0]].toarray())
        contexts, roles = load_context_map(context_path, self.input_path.stem, ["G1", "G0"])
        predictor = WANDPredictor(checkpoint=self.checkpoint, device="cpu")
        cache = predictor.build_niche_cache(adata=self.source, contexts=contexts, matrix_layer="X", context_config=config.context)
        self.assertEqual(cache.context_gene_count, 4)
        expected, scores = predictor.denoise_adata(self.source, genes=["G1", "G0"], matrix_layer="counts", context_layer="X", contexts=contexts, roles=roles, batch_size=3, context_config=config.context, adjustment_config=config.adjustment)
        np.testing.assert_array_equal(generated.layers["denoised_counts"].toarray(), expected.layers["denoised_counts"].toarray())
        with np.load(self.root / "first" / "scores.npz") as saved:
            for key, value in scores.items():
                np.testing.assert_array_equal(saved[key], value)
        infer_main(self._base_args("reloaded") + ["--config", str(config_path), "--genes", "G1,G0", "--context-map", str(context_path)])
        reloaded = ad.read_h5ad(self.root / "reloaded" / "WAND.h5ad")
        np.testing.assert_array_equal(generated.layers["denoised_counts"].toarray(), reloaded.layers["denoised_counts"].toarray())
        reference = self.source.copy()
        reference.obs["reference_valid"] = np.arange(reference.n_obs) % 3 != 0
        reference.layers["mean_count_per_cell"] = reference.X.copy()
        reference_path = self.root / "reference.h5ad"
        reference.write_h5ad(reference_path)
        evaluate_main(["--raw", str(self.input_path), "--estimate", str(self.root / "first" / "WAND.h5ad"), "--reference", str(reference_path), "--genes", "G1,G0", "--output-dir", str(self.root / "evaluation")])
        metrics = pd.read_csv(self.root / "evaluation" / "metrics.csv")
        self.assertEqual(set(metrics["method"]), {"Raw", "WAND"})
        self.assertEqual(len(metrics), 4)
        self.assertTrue(np.isfinite(metrics["pearson"]).all())

    def test_all_genes_cli_flags_override_json(self):
        config = InferenceConfig(matrix_layer="missing", context_layer="missing", device="cuda", batch_size=1, threads=1, context=ContextConfig(per_role=0, context_gene_count=99, ring_ks=(1, 2, 3, 4)))
        path, context_path = self.root / "override.json", self.root / "all_contexts.csv"
        config.to_json(path)
        infer_main(self._base_args("all") + ["--config", str(path), "--all-genes", "--matrix-layer", "X", "--context-layer", "X", "--device", "cpu", "--batch-size", "4", "--threads", "2", "--per-role", "1", "--save-context-map", str(context_path), "--slide-id", "custom_slide"])
        generated = ad.read_h5ad(self.root / "all" / "WAND.h5ad")
        self.assertEqual(generated.var_names.tolist(), self.source.var_names.tolist())
        self.assertEqual(torch.get_num_threads(), 2)
        contexts, roles = load_context_map(context_path, "custom_slide", self.source.var_names.tolist())
        self.assertTrue(any(contexts.values()))
        expected, _ = WANDPredictor(checkpoint=self.checkpoint, device="cpu").denoise_adata(self.source, genes=self.source.var_names.tolist(), matrix_layer="X", context_layer="X", contexts=contexts, roles=roles, batch_size=4, context_config=config.context, adjustment_config=config.adjustment)
        np.testing.assert_array_equal(generated.layers["denoised_counts"].toarray(), expected.layers["denoised_counts"].toarray())

    def test_target_gene_cli_options_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                infer_main(self._base_args("invalid") + ["--genes", "G0", "--all-genes"])
        self.assertEqual(error.exception.code, 2)

    def test_run_inference_accepts_config_object_and_defaults_to_x_layer(self):
        config = InferenceConfig(matrix_layer="counts", device="cpu", batch_size=4, context=ContextConfig(per_role=1))
        result = run_inference(input_path=self.input_path, checkpoint=self.checkpoint, genes=["G0"], output_dir=self.root / "object", config=config)
        np.testing.assert_array_equal(result.layers["raw_counts"].toarray(), self.source.layers["counts"][:, [0]].toarray())
        default_x = run_inference(input_path=self.input_path, checkpoint=self.checkpoint, genes=["G0"], output_dir=self.root / "default_x", per_role=1, device="cpu")
        np.testing.assert_array_equal(default_x.layers["raw_counts"].toarray(), self.source.X[:, [0]].toarray())


if __name__ == "__main__":
    unittest.main()
