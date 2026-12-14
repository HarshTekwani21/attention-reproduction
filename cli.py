"""Attention mechanics demo (original code; inspired by Vaswani et al. 2017).

Demo 1: fixed identity projections on one-hot tokens -> copy-by-position.
Demo 2: fit ONLY a scalar score scale `a` (logits = a * QK^T/sqrt(d)) by
hand-derived gradient descent so attention weights approach the identity
(copy) target. No projections are trained -- this is an honest, tiny
scalar fit on top of a correct forward pass, plus masking checks.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attention import MultiHeadAttention, scaled_dot_product_attention, softmax  # noqa: E402


def fmt(M, nd=3):
    return np.array2string(np.asarray(M), precision=nd, suppress_small=False, max_line_width=100)


def demo1_copy():
    print("=== Demo 1: copy-by-position with identity projections ===")
    X = np.eye(4)  # 4 tokens, one-hot embeddings (d_model=4)
    mha = MultiHeadAttention(d_model=4, n_heads=1, seed=0)
    mha.set_identity_projections()
    out, weights = mha.forward(X, causal=False)
    w = weights[0]
    print("Tokens: e0 e1 e2 e3 (one-hot). Attention weights (rows sum to 1):")
    print(fmt(w))
    print("Row sums:", np.round(w.sum(axis=1), 6).tolist())
    argmax = w.argmax(axis=1).tolist()
    print("Argmax per row (should be [0, 1, 2, 3] = copy own position):", argmax)
    print("Output rows (should be closest to own token):")
    print(fmt(out))
    assert argmax == [0, 1, 2, 3]
    np.testing.assert_allclose(w.sum(axis=1), np.ones(4), atol=1e-9)
    return w


def demo2_scalar_fit():
    print("\n=== Demo 2: fit a single scalar score-scale `a` by gradient descent ===")
    print("(Only `a` is learned; Q/K/V projections stay fixed at identity.)")
    Q = K = V = np.eye(4)
    S = (Q @ K.T) / np.sqrt(4.0)          # base scores
    Y = np.eye(4)                          # target weights: copy target

    def loss_and_grad(a):
        W = softmax(a * S, axis=-1)
        diff = W - Y
        loss = float(np.mean(diff ** 2))
        dW = 2.0 * diff / diff.size        # dL/dW
        # softmax Jacobian (row-wise): dL/dlogit_j = W_j*(dW_j - sum_k dW_k W_k)
        row_dot = np.sum(dW * W, axis=1, keepdims=True)
        dlogit = W * (dW - row_dot)
        grad_a = float(np.sum(dlogit * S))  # logits = a*S  -> d/d a = S
        return loss, grad_a, W

    a, lr, steps = 1.0, 2.0, 300
    loss0, _, _ = loss_and_grad(a)
    print(f"init: a={a:.4f} loss={loss0:.6f}")
    for _ in range(steps):
        loss, grad, _ = loss_and_grad(a)
        a -= lr * grad
    loss_end, _, W_end = loss_and_grad(a)
    print(f"final after {steps} steps (lr={lr}): a={a:.4f} loss={loss_end:.6f}")
    print("Final attention weights:")
    print(fmt(W_end))
    print(f"Loss decreased: {loss0:.6f} -> {loss_end:.6f}; "
          f"diagonal mean weight={np.mean(np.diag(W_end)):.4f} (target 1.0)")
    assert loss_end < 0.2 * loss0
    return a, loss0, loss_end


def demo3_masking():
    print("\n=== Demo 3: causal mask check ===")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 8))
    mha = MultiHeadAttention(d_model=8, n_heads=2, seed=1)
    out1, _ = mha.forward(X, causal=True)
    X2 = X.copy()
    X2[4] = rng.normal(size=8) * 5.0      # perturb only the FUTURE (last) token
    out2, _ = mha.forward(X2, causal=True)
    max_past_change = float(np.max(np.abs(out1[:4] - out2[:4])))
    print(f"Perturbed last token; max change in outputs 0..3 (past) = {max_past_change:.3e}")
    print(f"Max change in output 4 (the perturbed position) = {float(np.max(np.abs(out1[4]-out2[4]))):.3e}")
    assert max_past_change < 1e-9
    return max_past_change


def main():
    w = demo1_copy()
    a, loss0, loss_end = demo2_scalar_fit()
    past_change = demo3_masking()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "attention_demo.txt")
    with open(path, "w") as f:
        f.write("Demo 1 attention weights (identity projections, one-hot tokens):\n")
        f.write(fmt(w) + "\n\n")
        f.write(f"Demo 2 scalar fit: a_init=1.0 loss_init={loss0:.6f} "
                f"a_final={a:.6f} loss_final={loss_end:.6f}\n")
        f.write("Final weights:\n" + fmt(softmax(a * (np.eye(4) @ np.eye(4).T) / np.sqrt(4.0))) + "\n\n")
        f.write(f"Demo 3 causal mask: max past change after future perturbation = {past_change:.3e}\n")

    print(f"\nSaved: {path}")
    print("Attention checks passed: copy argmax correct, scalar loss decreased, causal past unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
