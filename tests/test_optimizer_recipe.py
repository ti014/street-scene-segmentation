"""X02 optimizer option: baseline Adam unchanged, AdamW decays weights only."""

import unittest

import torch
from torch import nn

from src.models import SegFormerB0, UNet
from src.training import TrainingConfig, build_optimizer


class OptimizerConfigTest(unittest.TestCase):
    def test_defaults_keep_baseline_adam_without_decay(self) -> None:
        config = TrainingConfig.from_yaml("configs/unet-ce-dice.yaml")
        self.assertEqual((config.optimizer, config.weight_decay, config.learning_rate), ("adam", 0.0, 1e-4))

    def test_adamw_configs_differ_from_each_other_only_by_arch(self) -> None:
        unet = TrainingConfig.from_yaml("configs/unet-ce-dice-adamw.yaml")
        segformer = TrainingConfig.from_yaml("configs/segformer-b0-ce-dice-adamw.yaml")
        self.assertEqual((unet.optimizer, unet.weight_decay, unet.learning_rate), ("adamw", 0.01, 6e-5))
        self.assertEqual((unet.arch, segformer.arch), ("unet", "segformer_b0"))
        self.assertEqual(segformer.backend, "pytorch")
        self.assertEqual({**vars(unet), "arch": None, "backend": None},
                         {**vars(segformer), "arch": None, "backend": None})

    def test_recipe_c_changes_only_the_learning_rate_from_recipe_b(self) -> None:
        for model in ("unet-ce-dice", "segformer-b0-ce-dice"):
            recipe_b = TrainingConfig.from_yaml(f"configs/{model}-adamw.yaml")
            recipe_c = TrainingConfig.from_yaml(f"configs/{model}-adamw-lr1e-4.yaml")
            baseline = TrainingConfig.from_yaml(f"configs/{model}.yaml")
            self.assertEqual(recipe_c.learning_rate, baseline.learning_rate)
            self.assertEqual({**vars(recipe_b), "learning_rate": None}, {**vars(recipe_c), "learning_rate": None})
        unet = TrainingConfig.from_yaml("configs/unet-ce-dice-adamw-lr1e-4.yaml")
        segformer = TrainingConfig.from_yaml("configs/segformer-b0-ce-dice-adamw-lr1e-4.yaml")
        self.assertEqual({**vars(unet), "arch": None, "backend": None},
                         {**vars(segformer), "arch": None, "backend": None})

    def test_invalid_optimizer_settings_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "optimizer must be adam or adamw"):
            TrainingConfig(optimizer="sgd")
        with self.assertRaisesRegex(ValueError, "requires optimizer adamw"):
            TrainingConfig(weight_decay=0.01)
        for value in (-0.1, float("nan"), True):
            with self.assertRaisesRegex(ValueError, "weight_decay must be"):
                TrainingConfig(optimizer="adamw", weight_decay=value)


class BuildOptimizerTest(unittest.TestCase):
    def test_adam_matches_the_baseline_construction(self) -> None:
        model = UNet(base_channels=2)
        optimizer = build_optimizer(model, 1e-4)
        reference = torch.optim.Adam(model.parameters(), lr=1e-4)
        self.assertIs(type(optimizer), torch.optim.Adam)
        self.assertEqual(optimizer.state_dict()["param_groups"], reference.state_dict()["param_groups"])
        with self.assertRaisesRegex(ValueError, "requires optimizer adamw"):
            build_optimizer(model, 1e-4, "adam", 0.01)

    def test_adamw_decays_weights_but_not_biases_or_norms(self) -> None:
        for model in (UNet(base_channels=2), SegFormerB0(num_classes=4)):
            optimizer = build_optimizer(model, 6e-5, "adamw", 0.01)
            self.assertIs(type(optimizer), torch.optim.AdamW)
            decay, no_decay = optimizer.param_groups
            self.assertEqual((decay["weight_decay"], no_decay["weight_decay"]), (0.01, 0.0))
            self.assertTrue(all(parameter.ndim > 1 for parameter in decay["params"]))
            self.assertTrue(all(parameter.ndim <= 1 for parameter in no_decay["params"]))
            grouped = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
            self.assertEqual(grouped, {id(parameter) for parameter in model.parameters()})
            self.assertEqual(len(grouped), len(decay["params"]) + len(no_decay["params"]))

    def test_adamw_step_shrinks_weights_only(self) -> None:
        model = nn.Sequential(nn.Conv2d(1, 1, 1), nn.BatchNorm2d(1))
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(2.0)
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer = build_optimizer(model, 0.1, "adamw", 0.5)
        for parameter in model.parameters():
            parameter.grad = torch.zeros_like(parameter)
        optimizer.step()
        conv_weight, conv_bias, norm_weight, norm_bias = model.parameters()
        torch.testing.assert_close(conv_weight, before[0] * (1 - 0.1 * 0.5))
        for parameter, original in ((conv_bias, before[1]), (norm_weight, before[2]), (norm_bias, before[3])):
            torch.testing.assert_close(parameter, original, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
