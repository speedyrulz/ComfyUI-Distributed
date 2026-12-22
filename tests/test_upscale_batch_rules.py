"""The 4n+1 frame rule applies to video VAEs only, with each VAE's own factor."""
import importlib.util
import types
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "upscale" / "batch_rules.py"
_spec = importlib.util.spec_from_file_location("dist_upscale_batch_rules_test", _PATH)
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)


class VideoBatchRuleTests(unittest.TestCase):
    def test_image_vae_takes_any_batch(self):
        for vae in (object(), types.SimpleNamespace(latent_dim=2), types.SimpleNamespace(latent_dim=1)):
            for batch in (1, 2, 3, 4, 6, 8):
                rules.check_video_batch_size(vae, batch)

    def test_wan_style_vae_needs_4n_plus_1(self):
        vae = types.SimpleNamespace(latent_dim=3, downscale_index_formula=(4, 8, 8))
        for batch in (1, 5, 9, 13):
            rules.check_video_batch_size(vae, batch)
        for batch in (2, 4, 6, 8):
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, "4n\\+1"):
                rules.check_video_batch_size(vae, batch)

    def test_image_vae_with_3d_latents_takes_any_batch(self):
        # ComfyUI sets not_video on image VAEs with 3D latents and encodes each image separately.
        vae = types.SimpleNamespace(latent_dim=3, not_video=True, downscale_index_formula=(4, 16, 16))
        for batch in (1, 2, 3, 4, 6):
            rules.check_video_batch_size(vae, batch)

    def test_other_temporal_factors_are_respected(self):
        vae = types.SimpleNamespace(latent_dim=3, downscale_index_formula=(8, 32, 32))
        rules.check_video_batch_size(vae, 9)
        with self.assertRaisesRegex(ValueError, "8n\\+1"):
            rules.check_video_batch_size(vae, 5)

    def test_video_vae_without_formula_defaults_to_4(self):
        vae = types.SimpleNamespace(latent_dim=3, downscale_index_formula=None)
        self.assertEqual(rules.video_vae_temporal_factor(vae), 4)


if __name__ == "__main__":
    unittest.main()
