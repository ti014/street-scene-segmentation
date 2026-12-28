"""Focused SegFormer-B0 model contract tests."""

import unittest

import torch

from src.models.segformer import (
    SEGFORMER_METADATA,
    SegFormerB0,
    validate_segformer_metadata,
)


class SegFormerModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_forward_resizes_logits_and_backward_is_finite(self) -> None:
        torch.manual_seed(42)
        model = SegFormerB0().train()
        inputs = torch.rand(2, 3, 64, 128, requires_grad=False)
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 4, 64, 128))
        self.assertTrue(torch.isfinite(logits).all())
        logits.square().mean().backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
        self.assertTrue(gradients)
        self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients))

    def test_normalization_buffers_are_the_imagenet_contract(self) -> None:
        model = SegFormerB0()
        torch.testing.assert_close(model.image_mean.flatten(), torch.tensor([0.485, 0.456, 0.406]))
        torch.testing.assert_close(model.image_std.flatten(), torch.tensor([0.229, 0.224, 0.225]))

    def test_scratch_initialization_is_deterministic(self) -> None:
        torch.manual_seed(7)
        first = SegFormerB0()
        torch.manual_seed(7)
        second = SegFormerB0()
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0, msg=name)

    def test_loads_legacy_checkpoint_keys(self) -> None:
        trained = SegFormerB0()
        legacy = trained.state_dict()
        renamed = {
            "network.segformer.stages.0.patch_embeddings.proj.weight":
                "network.segformer.encoder.patch_embeddings.0.proj.weight",
            "network.segformer.stages.0.blocks.0.attention.q_proj.weight":
                "network.segformer.encoder.block.0.0.attention.self.query.weight",
            "network.decode_head.linear_projections.0.proj.weight":
                "network.decode_head.linear_c.0.proj.weight",
        }
        for current_key, legacy_key in renamed.items():
            legacy[legacy_key] = legacy.pop(current_key)
        restored = SegFormerB0()
        restored.load_state_dict(legacy, strict=True)
        for name, value in trained.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0, msg=name)

    def test_metadata_validation_separates_initialization_tracks(self) -> None:
        scratch = {**SEGFORMER_METADATA, "initialization": "scratch", "pretrained_scope": "none",
                   "pretrained_model_id": None, "pretrained_revision": None, "pretrained_sha256": None}
        validate_segformer_metadata(scratch)
        invalid = dict(scratch)
        invalid["pretrained_scope"] = "encoder_only_imagenet_1k"
        with self.assertRaisesRegex(ValueError, "pretrained_scope"):
            validate_segformer_metadata(invalid)


if __name__ == "__main__":
    unittest.main()
