import unittest

import torch

from CryoNetRefine.model.layers.triangular_mult import (
    TriangleMultiplicationIncoming,
    TriangleMultiplicationOutgoing,
)


class TriangleMultiplicationChunkingTest(unittest.TestCase):
    def _assert_chunked_matches_full(self, module_class):
        torch.manual_seed(7)
        module = module_class(dim=8).eval()
        for parameter in module.parameters():
            parameter.data.normal_(mean=0.0, std=0.2)

        x = torch.randn((1, 7, 7, 8))
        mask = torch.randint(0, 2, (1, 7, 7), dtype=torch.float32)

        expected = module(x, mask, chunk_size=None)
        actual = module(x, mask, chunk_size=3)

        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_outgoing_chunked_matches_full(self):
        self._assert_chunked_matches_full(TriangleMultiplicationOutgoing)

    def test_incoming_chunked_matches_full(self):
        self._assert_chunked_matches_full(TriangleMultiplicationIncoming)


if __name__ == "__main__":
    unittest.main()
