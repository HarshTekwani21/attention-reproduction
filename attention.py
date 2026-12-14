"""Scaled dot-product and multi-head attention from scratch (NumPy only).

Original educational implementation inspired by Vaswani et al. (2017):
Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V
Hand-written numerically-stable softmax, optional causal mask.
No positional encoding is added here, so a bare layer is permutation
equivariant (changing sequence order permutes the outputs the same way).
"""
import numpy as np


def softmax(x, axis=-1):
    """Numerically stable softmax."""
    x = np.asarray(x, dtype=float)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, causal=False):
    """Q: (..., seq_q, d_k), K: (..., seq_k, d_k), V: (..., seq_k, d_v).

    Returns (output, weights) with weights of shape (..., seq_q, seq_k).
    """
    Q = np.asarray(Q, dtype=float)
    K = np.asarray(K, dtype=float)
    V = np.asarray(V, dtype=float)
    d_k = Q.shape[-1]
    scores = (Q @ np.swapaxes(K, -1, -2)) / np.sqrt(float(d_k))
    if causal:
        seq_q, seq_k = scores.shape[-2], scores.shape[-1]
        mask = np.triu(np.ones((seq_q, seq_k), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    weights = softmax(scores, axis=-1)
    output = weights @ V
    return output, weights


class MultiHeadAttention:
    def __init__(self, d_model, n_heads, seed=0):
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        rng = np.random.default_rng(seed)
        scale = np.sqrt(1.0 / self.d_model)
        self.Wq = rng.normal(0.0, scale, size=(self.d_model, self.d_model))
        self.Wk = rng.normal(0.0, scale, size=(self.d_model, self.d_model))
        self.Wv = rng.normal(0.0, scale, size=(self.d_model, self.d_model))
        self.Wo = rng.normal(0.0, scale, size=(self.d_model, self.d_model))

    def set_identity_projections(self):
        """Hand-set all projections to identity (used in the toy demo)."""
        eye = np.eye(self.d_model)
        self.Wq, self.Wk, self.Wv, self.Wo = eye.copy(), eye.copy(), eye.copy(), eye.copy()

    def forward(self, X, causal=False):
        """X: (seq, d_model) -> (output (seq, d_model), weights (n_heads, seq, seq))"""
        X = np.asarray(X, dtype=float)
        seq = X.shape[0]
        Q = X @ self.Wq.T
        K = X @ self.Wk.T
        V = X @ self.Wv.T

        def split_heads(T):
            # (seq, d_model) -> (n_heads, seq, d_head)
            return T.reshape(seq, self.n_heads, self.d_head).transpose(1, 0, 2)

        Qh, Kh, Vh = split_heads(Q), split_heads(K), split_heads(V)
        heads, all_weights = [], []
        for h in range(self.n_heads):
            out_h, w_h = scaled_dot_product_attention(Qh[h], Kh[h], Vh[h], causal=causal)
            heads.append(out_h)
            all_weights.append(w_h)
        concat = np.concatenate(heads, axis=-1)       # (seq, d_model)
        output = concat @ self.Wo.T
        return output, np.stack(all_weights, axis=0)
