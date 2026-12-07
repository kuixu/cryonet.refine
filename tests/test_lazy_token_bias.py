import os
import unittest
from unittest.mock import patch

import torch
from torch import nn

from CryoNetRefine.model.modules.diffusion_conditioning import (
    lazy_token_bias_enabled,
)
from CryoNetRefine.model.modules.transformers import DiffusionTransformer


class LazyTokenBiasTest(unittest.TestCase):
    def test_feature_flag_defaults_off_and_accepts_boolean_values(self):
        env = dict(os.environ)
        env.pop("CRYONET_REFINE_LAZY_TOKEN_BIAS", None)
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(lazy_token_bias_enabled())
        with patch.dict(os.environ, {"CRYONET_REFINE_LAZY_TOKEN_BIAS": "true"}):
            self.assertTrue(lazy_token_bias_enabled())
        with patch.dict(os.environ, {"CRYONET_REFINE_LAZY_TOKEN_BIAS": "invalid"}):
            with self.assertRaisesRegex(ValueError, "must be a boolean"):
                lazy_token_bias_enabled()

    def test_lazy_projection_matches_materialized_bias(self):
        torch.manual_seed(23)
        transformer = DiffusionTransformer(
            depth=3,
            heads=2,
            dim=8,
            dim_single_cond=8,
        ).eval()
        projectors = nn.ModuleList(
            [
                nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 2, bias=False))
                for _ in range(3)
            ]
        ).eval()
        for module in (transformer, projectors):
            for parameter in module.parameters():
                parameter.data.normal_(mean=0.0, std=0.15)

        a = torch.randn((1, 5, 8))
        s = torch.randn((1, 5, 8))
        z = torch.randn((1, 5, 5, 4))
        mask = torch.ones((1, 5))
        eager_bias = torch.cat([projector(z) for projector in projectors], dim=-1)

        with torch.no_grad():
            expected = transformer(a, s, bias=eager_bias, mask=mask)
            actual = transformer(
                a,
                s,
                mask=mask,
                bias_source=z,
                bias_projectors=projectors,
            )

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
