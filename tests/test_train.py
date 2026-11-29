from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from wand.model import build_model
from wand.train import (
    SlidePermutationContext,
    assign_spot_labels,
    certify_primary_source_evidence,
    certify_source_evidence,
    conditional_source_evidence,
    fit_batches,
    labeling,
    compute_multitask_loss,
    source_spot_maps,
)


class SupervisionTests(unittest.TestCase):
    def test_bh_is_applied_per_gene_slide(self) -> None:
        evidence = pd.DataFrame(
            {
                "slide_id": ["slide_a"] * 5,
                "gene_id": ["GENEA"] * 4 + ["GENEB"],
                "delta_mean": [0.8, -0.1, -0.1, -0.1, 0.8],
                "delta_prevalence": [0.0] * 5,
                "p_amount": [0.013, 0.9, 0.9, 0.9, 0.013],
                "p_prevalence": [0.9] * 5,
                "p_join": [0.9] * 5,
            }
        )
        result = certify_source_evidence(evidence, alpha=0.05, route="conditional")
        self.assertEqual(
            result["source_certified_conditional"].tolist(),
            [False, False, False, False, True],
        )
        np.testing.assert_allclose(result["q_amount_bh_conditional"].iloc[[0, 4]], [0.052, 0.013])

    def test_conditional_evidence_filters_by_gene_and_reuses_permutations(self) -> None:
        labels_by_k = {3: np.asarray(["A"] * 4 + ["B"] * 4 + ["C"] * 4)}
        expression = np.asarray([10.0] * 4 + [5.0] * 4 + [0.0] * 4)
        rng = np.random.default_rng(17)
        context = SlidePermutationContext(
            blocks=np.arange(12, dtype=np.int32),
            permutation_indices=np.stack([rng.permutation(12) for _ in range(499)]),
        )
        primary = pd.DataFrame(
            {
                "slide_id": ["slide_a"] * 4,
                "gene_id": ["GENEA", "GENEA", "GENEA", "OTHER_GENE"],
                "K": [3, 3, 3, 3],
                "domain": ["A", "B", "C", "B"],
                "source_certified_primary": [True, False, False, True],
                "p_join": [0.001, 0.001, 0.9, 0.001],
            }
        )
        result = conditional_source_evidence(
            expression,
            labels_by_k,
            context,
            primary,
            slide_id="slide_a",
            gene_id="GENEA",
            alpha=0.2,
            min_domain_spots=3,
        )
        self.assertEqual(set(result["domain"]), {"B", "C"})
        self.assertTrue(bool(result[result["domain"].eq("B")].iloc[0]["source_certified_conditional"]))

    def test_single_k_and_multi_k_source_spot_maps(self) -> None:
        with patch(
            "wand.train.labeling._consensus",
            side_effect=AssertionError("single-K support must not call consensus"),
        ):
            routes = source_spot_maps(
                pd.DataFrame({"K": [20], "domain": ["source"], "source_certified_primary": [True]}),
                pd.DataFrame(columns=["K", "domain", "source_certified_conditional"]),
                pd.DataFrame({"K": [20], "domain": ["ring"], "local_ring_source_certified": [True]}),
                {20: np.asarray(["source", "other", "ring"])},
                n_spots=3,
            )
        self.assertEqual(routes["global_source"].tolist(), [True, False, False])
        self.assertEqual(routes["local_structure"].tolist(), [False, False, True])

        k_values = (6, 8, 10, 12, 15, 18)
        multi = source_spot_maps(
            pd.DataFrame({"K": [6, 8], "domain": ["s_6", "s_8"], "source_certified_primary": [True, True]}),
            pd.DataFrame({"K": [10, 12], "domain": ["s_10", "s_12"], "source_certified_conditional": [True, True]}),
            pd.DataFrame({"K": list(k_values), "domain": [f"r_{k}" for k in k_values], "local_ring_source_certified": [True] * 6}),
            {k: np.asarray([f"s_{k}", f"r_{k}", f"o_{k}"]) for k in k_values},
            n_spots=3,
        )
        self.assertEqual(multi["global_source"].tolist(), [True, False, False])
        self.assertEqual(multi["local_structure"].tolist(), [False, True, False])

    def test_positive_and_hard_labels_are_independent(self) -> None:
        routes = {
            "global_source": np.asarray([True, False, False, False, False]),
            "local_structure": np.asarray([False, True, True, True, False]),
        }
        edges = np.asarray([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int64)
        labels = assign_spot_labels(
            routes=routes,
            expression=np.asarray([3.0, 0.8, 0.8, 0.8, 0.1]),
            local_expression=np.asarray([0.1, 0.8, 0.8, 0.8, 0.1]),
            meso_expression=np.asarray([0.1, 0.8, 0.8, 0.8, 0.1]),
            active_tissue=np.ones(5, dtype=bool),
            edges=edges,
            q_low=0.5,
            q_mid=1.5,
            q_hi=2.5,
            min_component_size=3,
        )
        self.assertEqual(int(labels.loc[0, "exist_target"]), 1)
        self.assertEqual(int(labels.loc[0, "hard_target"]), 1)
        self.assertEqual(labels["label"].tolist(), ["positive"] * 4 + ["negative"])
        self.assertIs(assign_spot_labels, labeling.assign_spot_labels)
        self.assertIs(certify_primary_source_evidence, labeling.certify_primary_source_evidence)


class LossAndTrainerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.logits = torch.randn(4, 4, requires_grad=True)
        self.binary_logits = torch.randn(4, 5, requires_grad=True)
        self.out = {"class_logits": self.logits}
        for i, name in enumerate(("C_exist", "P_hard_negative", "uncertainty", "C_local", "C_meso")):
            self.out[name] = self.binary_logits[:, i].sigmoid()
        self.batch = {
            "label_class": torch.arange(4),
            "sample_weight": torch.ones(4),
            "binary_mask": torch.tensor([1.0, 1.0, 1.0, 0.0]),
            "exist_target": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "hard_target": torch.tensor([0.0, 0.0, 1.0, 0.0]),
            "support_mask": torch.ones(4),
            "local_support_target": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "meso_support_target": torch.tensor([1.0, 0.0, 0.0, 0.0]),
        }

    def test_loss_backprop_and_uncertainty_mask(self):
        for supervise_all in (False, True):
            total, components = compute_multitask_loss(
                self.out, self.batch, hard_supervision_all_labeled=supervise_all
            )
            self.assertTrue(torch.isfinite(total))
            self.assertTrue(all(torch.isfinite(v) for v in components.values()))
            total.backward(retain_graph=True)

        self.batch["uncertainty_mask"] = torch.tensor([1.0, 1.0, 1.0, 0.0])
        _, masked = compute_multitask_loss(self.out, self.batch)
        self.assertEqual(masked["uncertainty_bce"].item(), 0.0)

    def test_fit_batches_with_cosine_schedule(self):
        torch.set_num_threads(2)
        model = build_model(
            {
                "hidden_dim": 16,
                "gene_dim": 8,
                "num_heads": 4,
                "transformer_layers": 1,
                "dropout": 0.0,
                "gene_embedding_size": 16,
                "axial_hidden_dim": 8,
                "axial_heads": 2,
                "role_capacity": 2,
                "axial_ffn_dropout": 0.0,
            },
            device="cpu",
        )
        rng = np.random.default_rng(29)
        labels = np.arange(8) % 4
        batch = {
            "context_features": rng.normal(size=(8, 5, 4, 7)),
            "context_gene_ids": np.tile([1, 2, 3, 4], (8, 1)),
            "target_gene_id": np.full(8, 5),
            "context_mask": np.ones((8, 4), dtype=bool),
            "context_role_ids": np.tile([1, 1, 2, 2], (8, 1)),
            "label_class": labels,
            "sample_weight": np.ones(8),
            "binary_mask": (labels != 3).astype(float),
            "exist_target": (labels == 0).astype(float),
            "hard_target": (labels == 2).astype(float),
            "support_mask": np.ones(8),
            "local_support_target": (labels == 0).astype(float),
            "meso_support_target": (labels == 0).astype(float),
        }
        initial = {n: p.detach().clone() for n, p in model.named_parameters()}
        history = fit_batches(
            model, [batch], epochs=2, learning_rate=1e-3, lr_schedule="cosine", seed=29,
            device="cpu",
        )
        self.assertGreater(history[0]["lr"], history[1]["lr"])
        self.assertTrue(any(not torch.equal(p, initial[n]) for n, p in model.named_parameters()))

    def test_saturated_probabilities_and_autocast_heads_stay_fp32_and_finite(self):
        saturated = {
            "class_logits": self.out["class_logits"].detach().clone().requires_grad_(True),
            "C_exist": torch.tensor([1.0, 0.0, 1.0, 0.0], requires_grad=True),
            "P_hard_negative": torch.tensor([1.0, 1.0, 0.0, 0.0], requires_grad=True),
            "uncertainty": torch.tensor([1.0, 0.0, 1.0, 0.0], requires_grad=True),
            "C_local": torch.tensor([0.0, 1.0, 1.0, 0.0], requires_grad=True),
            "C_meso": torch.tensor([0.0, 1.0, 0.0, 1.0], requires_grad=True),
        }
        total, parts = compute_multitask_loss(saturated, self.batch)
        self.assertTrue(torch.isfinite(total))
        self.assertLess(parts["exist_bce"].item(), 20.0)
        self.assertLess(parts["hard_bce"].item(), 20.0)
        total.backward()
        for value in saturated.values():
            self.assertIsNotNone(value.grad)
            self.assertTrue(torch.isfinite(value.grad).all())

        model = build_model(
            {
                "hidden_dim": 16,
                "gene_dim": 8,
                "num_heads": 4,
                "transformer_layers": 1,
                "dropout": 0.0,
                "gene_embedding_size": 16,
                "axial_hidden_dim": 8,
                "axial_heads": 2,
                "role_capacity": 2,
                "axial_ffn_dropout": 0.0,
            },
            device="cpu",
        ).eval()
        with torch.no_grad():
            model.exist_head.bias.fill_(9.0)
        batch = {
            "context_features": torch.zeros((2, 5, 4, 7), dtype=torch.float32),
            "context_gene_ids": torch.ones((2, 4), dtype=torch.long),
            "target_gene_id": torch.ones((2,), dtype=torch.long),
            "context_mask": torch.ones((2, 4), dtype=torch.bool),
            "context_role_ids": torch.tensor([[1, 1, 2, 2], [1, 1, 2, 2]], dtype=torch.long),
        }
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            out = model(**batch)
        for key, value in out.items():
            self.assertEqual(value.dtype, torch.float32, msg=key)
        self.assertTrue((out["C_exist"] < 1.0).all())


if __name__ == "__main__":
    unittest.main()
