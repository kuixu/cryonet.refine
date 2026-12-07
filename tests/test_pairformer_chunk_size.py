import os
import unittest
from unittest.mock import patch

import torch

from CryoNetRefine.model.layers.pairformer import (
    _add_pair_transition,
    _transition_chunk_size,
    _triangle_attention_chunk_size,
    _triangle_multiplication_chunk_size,
)
from CryoNetRefine.model.layers.transition import Transition
from CryoNetRefine.model.modules.encoders import PairwiseConditioning


class TriangleAttentionChunkSizeTest(unittest.TestCase):
    def test_keeps_existing_defaults(self):
        env = dict(os.environ)
        env.pop("CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE", None)
        with patch.dict(os.environ, env, clear=True):
            small = torch.empty((1, 384, 1))
            large = torch.empty((1, 385, 1))

            self.assertEqual(_triangle_attention_chunk_size(small, training=False), 512)
            self.assertEqual(_triangle_attention_chunk_size(large, training=False), 128)
            self.assertIsNone(_triangle_attention_chunk_size(large, training=True))

    def test_accepts_memory_override(self):
        with patch.dict(
            os.environ, {"CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE": "64"}
        ):
            actual = _triangle_attention_chunk_size(
                torch.empty((1, 1896, 1)), training=False
            )

        self.assertEqual(actual, 64)

    def test_rejects_invalid_override(self):
        for value in ("0", "-1", "not-an-integer"):
            with self.subTest(value=value):
                with patch.dict(
                    os.environ, {"CRYONET_REFINE_TRI_ATTN_CHUNK_SIZE": value}
                ):
                    with self.assertRaisesRegex(
                        ValueError, "must be a positive integer"
                    ):
                        _triangle_attention_chunk_size(
                            torch.empty((1, 1896, 1)), training=False
                        )

    def test_transition_chunk_size_is_opt_in(self):
        env = dict(os.environ)
        env.pop("CRYONET_REFINE_TRANSITION_CHUNK_SIZE", None)
        with patch.dict(os.environ, env, clear=True):
            self.assertIsNone(_transition_chunk_size(training=False))

        with patch.dict(
            os.environ, {"CRYONET_REFINE_TRANSITION_CHUNK_SIZE": "32"}
        ):
            self.assertEqual(_transition_chunk_size(training=False), 32)
            self.assertIsNone(_transition_chunk_size(training=True))

    def test_transition_chunk_size_rejects_invalid_override(self):
        for value in ("0", "-1", "not-an-integer"):
            with self.subTest(value=value):
                with patch.dict(
                    os.environ, {"CRYONET_REFINE_TRANSITION_CHUNK_SIZE": value}
                ):
                    with self.assertRaisesRegex(
                        ValueError, "must be a positive integer"
                    ):
                        _transition_chunk_size(training=False)

    def test_chunked_pair_transition_matches_full_residual(self):
        torch.manual_seed(11)
        transition = Transition(dim=8, hidden=32).eval()
        for parameter in transition.parameters():
            parameter.data.normal_(mean=0.0, std=0.2)
        z = torch.randn((1, 7, 9, 8))
        expected = z + transition(z)

        with patch.dict(
            os.environ, {"CRYONET_REFINE_TRANSITION_CHUNK_SIZE": "3"}
        ):
            actual = _add_pair_transition(z.clone(), transition, training=False)

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_chunked_pairwise_conditioner_matches_full(self):
        torch.manual_seed(17)
        conditioner = PairwiseConditioning(
            token_z=8,
            dim_token_rel_pos_feats=3,
            num_transitions=2,
        ).eval()
        for parameter in conditioner.parameters():
            parameter.data.normal_(mean=0.0, std=0.2)
        z = torch.randn((1, 7, 7, 8))
        rel_pos = torch.randn((1, 7, 7, 3))

        env = dict(os.environ)
        env.pop("CRYONET_REFINE_TRANSITION_CHUNK_SIZE", None)
        with torch.no_grad(), patch.dict(os.environ, env, clear=True):
            expected = conditioner(z, rel_pos)
        with torch.no_grad(), patch.dict(
            os.environ, {"CRYONET_REFINE_TRANSITION_CHUNK_SIZE": "3"}
        ):
            actual = conditioner(z, rel_pos)

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_triangle_multiplication_chunk_size_is_opt_in(self):
        env = dict(os.environ)
        env.pop("CRYONET_REFINE_TRI_MUL_CHUNK_SIZE", None)
        with patch.dict(os.environ, env, clear=True):
            self.assertIsNone(_triangle_multiplication_chunk_size(training=False))

        with patch.dict(os.environ, {"CRYONET_REFINE_TRI_MUL_CHUNK_SIZE": "32"}):
            self.assertEqual(_triangle_multiplication_chunk_size(training=False), 32)
            self.assertIsNone(_triangle_multiplication_chunk_size(training=True))


if __name__ == "__main__":
    unittest.main()
