# Attention Reproduction (original code)

[![CI](https://github.com/HarshTekwani21/attention-reproduction/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/attention-reproduction/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Install

Python 3.10+ and NumPy. Clone the repo and install:

```bash
pip install -r requirements.txt
python -m pytest -q    # 6 tests
python main.py         # run 3 demos, output -> outputs/attention_demo.txt
```

## Paper
- **Title:** Attention Is All You Need
- **Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **Year:** 2017 (NeurIPS)
- **arXiv:** https://arxiv.org/abs/1706.03762 (arXiv:1706.03762)

## Official reference implementation (not copied here)
- There is no single author-released GitHub repo from 2017. The
  Google-maintained implementation based on code provided by the authors
  is TensorFlow Models' Transformer:
  https://github.com/tensorflow/models/tree/master/official/transformer

> This subproject is a 100% original educational reproduction of the
> attention mechanism equations. No code was copied from any repo.

## What this reproduction covers / simplifies
- **Covers:** scaled dot-product attention
  `softmax(QKᵀ/√d_k)·V` with a hand-written numerically stable softmax,
  a multi-head attention layer (learned-size linear projections
  `Wq/Wk/Wv/Wo`, head splitting/concatenation), and an optional causal mask.
- **Demo 1 (fixed projections, no learning):** identity projections on
  one-hot tokens give a copy-by-position alignment — argmax of each row
  is its own position.
- **Demo 2 (tiny honest learning):** only a **single scalar** score scale
  `a` (logits `= a·QKᵀ/√d_k`) is fitted by gradient descent with a
  hand-derived softmax-Jacobian gradient, targeting identity (copy)
  weights. Projections are *not* trained — this is framed as attention
  mechanics, not fake full training.
- **Demo 3:** causal-mask experiment — perturbing a future token leaves
  past outputs exactly unchanged.
- **Simplifies:** no positional encoding, no feed-forward network, no
  residual stack, no full Transformer training. Because there is no
  positional encoding, the bare layer is permutation equivariant (tested).

## Run
```bash
python main.py
python tests/test_smoke.py   # or: python -m pytest tests/test_smoke.py
```
Output: attention matrices to stdout and `outputs/attention_demo.txt`.

## Observed results
- Demo 1 weights: diagonal `0.355`, off-diagonal `0.215` per row; argmax
  per row `[0, 1, 2, 3]` (copy own position ✓); rows sum to 1.
- Demo 2 scalar fit: `a` goes `1.0000 → 6.9686` (300 steps, lr=2.0),
  loss `0.138821 → 0.002367`; final diagonal mean weight `0.9157`.
- Demo 3 causal check: after perturbing the last token, max change in
  past outputs `0.000e+00`, while the perturbed position changes by `7.773`.
