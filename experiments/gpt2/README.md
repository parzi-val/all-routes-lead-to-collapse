# Experiment 1 — Geometric Assumptions in Pretrained GPT-2

Tests whether Assumption A4 (uniform key norms) is violated in pretrained GPT-2
models, whether key geometry collapses to a low-rank attractor, and whether
both predict attention-sink formation.

## Models

| Model | HF name | Layers | Heads | d_head |
|---|---|---|---|---|
| GPT-2 small  | `gpt2`        | 12 | 12 | 64 |
| GPT-2 medium | `gpt2-medium` | 24 | 16 | 64 |
| GPT-2 large  | `gpt2-large`  | 36 | 20 | 64 |
| GPT-2 XL     | `gpt2-xl`     | 48 | 25 | 64 |

Each notebook is identical except for Cell 4 (config). N=150 sequences,
SeqLen=128, WikiText-103 validation, fp32.

## What's measured

1. Key norm CV per layer/head — A4 violation
2. Max attention share per layer/head — primary sink metric
3. Correlation between norm CV and max attention share
4. Rank-r SVD of key distance matrices (VE@r) — low-rank invariant
5. Attractor pressure A(l) = VE1(l) × mean_max_share(l)
6. Null baselines for VE@r=8 — Gaussian (i.i.d. keys, matched mean/std) and
   shuffle (token positions permuted) — tests whether the low-rank collapse
   is real structure or a dimensionality artifact

## Findings

- **A4 is violated in every layer of every model** — no exceptions.
- **VE@r=8 clears both null baselines in all four models** (real ≈ 0.73–0.78
  vs. Gaussian null ≈ 0.29, shuffle null ≈ 0.41–0.51). The Gaussian null is
  identical (~0.294) across all four models because `d_head=64` is constant
  across the whole GPT-2 family and VE@r under the MDS formulation is a
  scale-invariant function of dimensionality alone (Marchenko–Pastur:
  GPT-2's `n=128 > d=64` puts it in the rank-deficient regime, `c=n/d=2`).
- **Decomposing real VE@8 into a marginal-distribution effect (shuffle −
  Gaussian) and a content/order effect (real − shuffle)** shows the
  content effect growing with scale: 0.26 (small) → 0.29 (medium) → 0.31
  (large). Bigger models' collapse is more attributable to genuine
  token-order structure, not just outlier key norms.
- **Sink onset (mean max-attn-share crossing 0.3) lands at 17–33% depth**
  across the family — roughly consistent with the "~25% depth" claim, but
  **completion is not**: gpt2-large and gpt2-xl climb to lock-in much more
  slowly than small/medium, and both show a sharp drop in sink-share at the
  very last layer (~0.14), a pattern not seen in Pythia. gpt2-xl doesn't
  cross the stricter 0.5 threshold until layer 29/48 (60% depth) — this is
  why the P* calibration in `../calibrate_pstar.py` rejects a fixed
  threshold as predictive out-of-sample.

See [`../calibrate_pstar.py`](../calibrate_pstar.py) and
[`../data/results/calibrate_pstar_results.json`](../data/results/calibrate_pstar_results.json)
for the cross-model threshold test, and
[`../../drafts/paper1_outline.md`](../../drafts/paper1_outline.md) §4 for how
this feeds into the paper.
