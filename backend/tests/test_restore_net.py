"""🧹 Photo repair (restore_net.py): the networks' shapes load the authors' checkpoints' keys, tiles join up, the
low-light gain carries to the full size, Amount mixes. Random weights (no download); skipped without torch."""
import unittest

import numpy as np

try:
    import torch
except ImportError:  # (the Mac's test run may not have torch on its path)
    torch = None

import restore_net as rn


def _rand(net):
    torch.manual_seed(0)
    net.load_state_dict({k: torch.randn_like(v) * 0.02 for k, v in net.state_dict().items()})
    return net.eval()


@unittest.skipIf(torch is None, "needs torch")
class TestRestoreNet(unittest.TestCase):
    def test_nafnet_keys_match_the_checkpoints(self):
        NAFNet, _ = rn._nets()
        keys = set(NAFNet(64, [2, 2, 4, 8], 12, [2, 2, 2, 2]).state_dict())
        for k in ("intro.weight", "ending.bias", "encoders.0.0.conv1.weight", "encoders.0.0.sca.1.weight", "encoders.0.0.norm1.weight",
                  "encoders.0.0.beta", "downs.3.weight", "middle_blks.11.gamma", "ups.0.0.weight", "decoders.3.1.conv5.bias"):
            self.assertIn(k, keys)

    def test_retinexformer_keys(self):
        _, Retinex = rn._nets()
        keys = set(Retinex(40, 1, (1, 2, 2)).state_dict())
        for k in ("body.0.estimator.depth_conv.weight", "body.0.denoiser.encoder_layers.0.0.blocks.0.0.rescale",
                  "body.0.denoiser.encoder_layers.1.0.blocks.1.1.fn.net.2.weight", "body.0.denoiser.bottleneck.blocks.1.0.pos_emb.2.weight",
                  "body.0.denoiser.decoder_layers.1.2.blocks.0.0.proj.bias", "body.0.denoiser.mapping.weight"):
            self.assertIn(k, keys)

    def test_tiles_and_amount(self):
        NAFNet, _ = rn._nets()
        net = _rand(NAFNet(16, [1, 1], 1, [1, 1]))
        old = rn.NAF["denoise"]
        rn.NAF["denoise"] = {**old, "tile": 64}
        try:
            rgb = (np.random.default_rng(0).random((100, 150, 3)) * 255).astype(np.uint8)
            out = rn.run("denoise", rgb, 1.0, net=net)
            self.assertEqual(out.shape, rgb.shape)
            whole = rn._tiles(net, rgb.astype(np.float32) / 255, 4096)
            tiled = rn._tiles(net, rgb.astype(np.float32) / 255, 64, overlap=16)
            self.assertLess(float(np.abs(whole - tiled).mean()), 0.05)  # the tiles join up
            self.assertTrue(np.array_equal(rn.run("denoise", rgb, 0.0, net=net), rgb))  # Amount 0: the original
        finally:
            rn.NAF["denoise"] = old

    def test_lowlight_gain_at_full_size(self):
        _, Retinex = rn._nets()
        net = _rand(Retinex(40, 1, (1, 2, 2)))
        old = rn.LOWLIGHT_SIDE
        rn.LOWLIGHT_SIDE = 64
        try:
            dark = np.full((120, 200, 3), 30, np.uint8)
            self.assertEqual(rn.run("lowlight", dark, 1.0, net=net).shape, dark.shape)
        finally:
            rn.LOWLIGHT_SIDE = old

    def test_swinir_models(self):
        from postprocess import realesrgan
        self.assertEqual(rn.swin_id("jpeg", {"jpeg": 12}), "swinir_jpeg10")
        self.assertEqual(rn.swin_id("denoise", {"engine": "swinir", "level": 50}), "swinir_dn50")
        self.assertIsNone(rn.swin_id("denoise", {"engine": "nafnet"}))
        for mid in ("swinir_real_m", "swinir_jpeg20", "swinir_dn25"):
            self.assertIn(mid, realesrgan.MODELS)
        net = realesrgan.swinir_net("jpeg").eval()
        rgb = (np.random.default_rng(1).random((70, 90, 3)) * 255).astype(np.uint8)
        self.assertEqual(rn.run("jpeg", rgb, 1.0, net=net, tile=64).shape, rgb.shape)
        up = realesrgan.swinir_net("real_m").eval()
        with torch.no_grad():
            self.assertEqual(tuple(up(torch.rand(1, 3, 20, 28)).shape), (1, 3, 80, 112))
        keys = set(realesrgan.swinir_net("real_l").state_dict())
        self.assertIn("conv_after_body.4.weight", keys)  # (3conv)

    def test_unknown_kind(self):
        with self.assertRaises(ValueError):
            rn.run("paint", np.zeros((8, 8, 3), np.uint8), 1.0, net=object())


if __name__ == "__main__":
    unittest.main()
