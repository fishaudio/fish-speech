import unittest

import torch

from fish_speech.models.dac import modded_dac, rvq


class TestDacCausalConvAndPad1d(unittest.TestCase):
    def test_causal_conv_remove_weight_norm_preserves_output(self):
        x = torch.randn(2, 4, 16)
        for module in (modded_dac, rvq):
            with self.subTest(module=module.__name__):
                layer = module.CausalConvNet(4, 6, kernel_size=3).weight_norm()
                expected = layer(x)
                returned = layer.remove_weight_norm()
                self.assertIs(returned, layer)
                self.assertFalse(hasattr(layer.conv, "parametrizations"))
                torch.testing.assert_close(layer(x), expected)

    def test_causal_trans_conv_remove_weight_norm_preserves_output(self):
        x = torch.randn(2, 4, 8)
        for module in (modded_dac, rvq):
            with self.subTest(module=module.__name__):
                layer = module.CausalTransConvNet(
                    4, 6, kernel_size=4, stride=2
                ).weight_norm()
                expected = layer(x)
                returned = layer.remove_weight_norm()
                self.assertIs(returned, layer)
                self.assertFalse(hasattr(layer.conv, "parametrizations"))
                torch.testing.assert_close(layer(x), expected)

    def test_pad1d_default_and_zeros_mode(self):
        x = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
        expected = torch.tensor(
            [[[0.0, 0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 5.0, 0.0]]]
        )
        for module in (modded_dac, rvq):
            with self.subTest(module=module.__name__):
                torch.testing.assert_close(module.pad1d(x, (1, 1)), expected)
                torch.testing.assert_close(
                    module.pad1d(x, (1, 1), mode="zeros"), expected
                )


if __name__ == "__main__":
    unittest.main()
