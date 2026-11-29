import tempfile
import unittest
import pickle
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

import torch

from wand.model import WANDModel, build_model, load_model_checkpoint, resolve_device, save_model_checkpoint


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        self.config = {
            "hidden_dim": 16,
            "gene_dim": 8,
            "num_heads": 4,
            "transformer_layers": 1,
            "dropout": 0.0,
            "gene_embedding_size": 32,
            "axial_hidden_dim": 8,
            "axial_heads": 2,
            "role_capacity": 2,
            "axial_ffn_dropout": 0.0,
        }
        self.inputs = {
            "context_features": torch.randn(3, 5, 4, 7),
            "context_gene_ids": torch.tensor([[1, 2, 3, 4]]).expand(3, -1),
            "target_gene_id": torch.tensor([5, 6, 7]),
            "context_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]]).bool(),
            "context_role_ids": torch.tensor([[1, 1, 2, 2], [1, 1, 0, 0], [0, 0, 0, 0]]),
        }

    def test_forward_with_missing_roles(self):
        model = build_model(self.config, device="cpu").eval()
        self.assertIsInstance(model, WANDModel)
        out = model(**self.inputs)
        self.assertEqual(
            set(out),
            {"class_logits", "C_exist", "P_hard_negative", "C_local", "C_meso", "uncertainty"},
        )
        self.assertEqual(out["class_logits"].shape, (3, 4))
        for name, tensor in out.items():
            self.assertTrue(torch.isfinite(tensor).all(), name)

    def test_strict_checkpoint_round_trip(self):
        """Reload all checkpoint fields safely and reject mismatched model keys."""
        model = build_model(self.config, device="cpu").eval()
        expected = model(**self.inputs)["class_logits"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_model_checkpoint(path, model, self.config, completed_epoch=18)
            with mock.patch("wand.model.checkpoint.torch.load", wraps=torch.load) as loader:
                loaded, recovered = load_model_checkpoint(path, device="cpu")
            loader.assert_called_once_with(path, map_location="cpu", weights_only=True)
            self.assertEqual(recovered["config"], self.config)
            self.assertEqual(recovered["completed_epoch"], 18)
            torch.testing.assert_close(
                loaded.eval()(**self.inputs)["class_logits"], expected, rtol=0, atol=0
            )
            recovered["model_state"].pop(next(iter(recovered["model_state"])))
            torch.save(recovered, path)
            with self.assertRaises(RuntimeError):
                load_model_checkpoint(path, device="cpu")

            save_model_checkpoint(path, model, self.config, completed_epoch=18)
            unexpected = torch.load(path, map_location="cpu", weights_only=True)
            unexpected["model_state"]["unexpected_layer.weight"] = torch.zeros((2, 2))
            torch.save(unexpected, path)
            with self.assertRaises(RuntimeError):
                load_model_checkpoint(path, device="cpu")

    def test_checkpoint_rejects_objects_outside_safe_weights_format(self):
        """Reject pickle globals without falling back to unrestricted loading."""
        model = build_model(self.config, device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            torch.save({
                "config": self.config,
                "model_state": model.state_dict(),
                "metadata": SimpleNamespace(epoch=1),
            }, path)
            with self.assertRaises(pickle.UnpicklingError):
                load_model_checkpoint(path, device="cpu")

    def test_resolve_auto_device_uses_cuda_availability_case_insensitively(self):
        for available, expected in ((True, "cuda"), (False, "cpu")):
            for requested in ("auto", "AUTO", "AuTo"):
                with self.subTest(available=available, requested=requested):
                    with mock.patch("torch.cuda.is_available", return_value=available) as is_available:
                        self.assertEqual(resolve_device(requested), torch.device(expected))
                    is_available.assert_called_once_with()

    def test_resolve_explicit_device_preserves_request_without_probing_cuda(self):
        for requested in ("cpu", "cuda:0", torch.device("cpu"), torch.device("cuda:0")):
            with self.subTest(requested=requested):
                with mock.patch("torch.cuda.is_available") as is_available:
                    self.assertEqual(resolve_device(requested), torch.device(requested))
                is_available.assert_not_called()

    def test_auto_device_build_and_checkpoint_reload_on_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            model = build_model(self.config, device="auto")
            self.assertEqual(next(model.parameters()).device, torch.device("cpu"))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "checkpoint.pt"
                save_model_checkpoint(path, model, self.config)
                loaded, _ = load_model_checkpoint(path, device="AUTO")
            self.assertEqual(next(loaded.parameters()).device, torch.device("cpu"))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, loaded.state_dict()[name], rtol=0, atol=0)

    def test_expected_active_module_prefixes(self):
        model = build_model(self.config, device="cpu")
        prefixes = {key.split(".")[0] for key in model.state_dict()}
        self.assertEqual(
            prefixes,
            {
                "gene_embedding",
                "gene_proj",
                "feature_proj",
                "scale_embedding",
                "role_context_scale_axial",
                "cross_attention",
                "role_fuse",
                "scale_mixer",
                "cls_token",
                "class_head",
                "exist_head",
                "hard_head",
                "uncertainty_head",
                "local_head",
                "meso_head",
            },
        )
        self.assertEqual(
            set(dict(model.role_context_scale_axial.named_children())),
            {"input_norm", "down_projection", "context_scale_axis", "gene_axis", "up_projection"},
        )
        self.assertEqual(
            set(dict(model.role_context_scale_axial.named_parameters(recurse=False))),
            {"context_scale_gate", "gene_gate"},
        )


if __name__ == "__main__":
    unittest.main()
