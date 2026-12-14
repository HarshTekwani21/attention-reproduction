import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from attention import MultiHeadAttention, scaled_dot_product_attention, softmax  # noqa: E402


class TestAttention(unittest.TestCase):
    def test_output_shape(self):
        mha = MultiHeadAttention(d_model=16, n_heads=4, seed=0)
        X = np.random.default_rng(0).normal(size=(7, 16))
        out, w = mha.forward(X)
        self.assertEqual(out.shape, (7, 16))
        self.assertEqual(w.shape, (4, 7, 7))

    def test_softmax_rows_sum_to_one(self):
        rng = np.random.default_rng(1)
        Q = rng.normal(size=(3, 5))
        K = rng.normal(size=(4, 5))
        V = rng.normal(size=(4, 6))
        _, w = scaled_dot_product_attention(Q, K, V)
        np.testing.assert_allclose(w.sum(axis=1), np.ones(3), atol=1e-9)
        np.testing.assert_allclose(softmax(np.array([[1000.0, 1001.0, 999.0]])).sum(), 1.0, atol=1e-9)

    def test_causal_mask_blocks_future(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(6, 8))
        mha = MultiHeadAttention(d_model=8, n_heads=2, seed=3)
        out1, _ = mha.forward(X, causal=True)
        X2 = X.copy()
        X2[5] = rng.normal(size=8) * 10.0  # perturb future token only
        out2, _ = mha.forward(X2, causal=True)
        np.testing.assert_allclose(out1[:5], out2[:5], atol=1e-9)
        # sanity: the perturbed position itself does change
        self.assertFalse(np.allclose(out1[5], out2[5]))

    def test_permutation_equivariance_without_posenc(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(5, 8))
        mha = MultiHeadAttention(d_model=8, n_heads=2, seed=5)
        out, _ = mha.forward(X, causal=False)
        perm = np.array([2, 0, 4, 1, 3])
        out_perm, _ = mha.forward(X[perm], causal=False)
        np.testing.assert_allclose(out_perm, out[perm], atol=1e-9)

    def test_single_token_edge_case(self):
        mha = MultiHeadAttention(d_model=8, n_heads=2, seed=6)
        X = np.random.default_rng(7).normal(size=(1, 8))
        out, w = mha.forward(X, causal=True)
        self.assertEqual(out.shape, (1, 8))
        self.assertEqual(w.shape, (2, 1, 1))
        np.testing.assert_allclose(w, np.ones((2, 1, 1)), atol=1e-9)
        self.assertTrue(np.all(np.isfinite(out)))

    def test_identity_projections_copy(self):
        mha = MultiHeadAttention(d_model=4, n_heads=1, seed=0)
        mha.set_identity_projections()
        _, w = mha.forward(np.eye(4))
        self.assertEqual(w[0].argmax(axis=1).tolist(), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
