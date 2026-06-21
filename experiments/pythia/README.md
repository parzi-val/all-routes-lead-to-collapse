# Experiment 1 — Geometric Assumptions in Pretrained Pythia

Same protocol as the GPT-2 family (see [`../gpt2/README.md`](../gpt2/README.md)),
extended with pre-/post-RoPE key geometry to measure how much RoPE
redistributes the collapsed geometry GPT-2 doesn't have to deal with.

## Models

| Model | HF name | Layers | Heads | d_head | LOAD_DTYPE |
|---|---|---|---|---|---|
| pythia-160m | `EleutherAI/pythia-160m` | 12 | 12 |  64 | float32 |
| pythia-410m | `EleutherAI/pythia-410m` | 24 | 16 |  64 | float32 |
| pythia-1b   | `EleutherAI/pythia-1b`   | 16 |  8 | 256 | float32 |
| pythia-1.4b | `EleutherAI/pythia-1.4b` | 24 | 16 | 128 | float32 |
| pythia-2.8b | `EleutherAI/pythia-2.8b` | 32 | 32 |  80 | bfloat16\* |

\* Hook casts to fp32 before projection, preserving measurement precision.
N=150 sequences, SeqLen=128, WikiText-103 validation, for all five.

## What's measured

Same six metrics as GPT-2, plus:
- Pre-RoPE and post-RoPE VE@r (two separate SVDs)
- RoPE resistance R(l) = VE1_pre(l) − VE1_post(l)
- Null baselines (Gaussian + shuffle) computed on **pre-RoPE** keys

## Findings

- **pythia-1b is the raw VE@8 outlier (0.57 vs. 0.73–0.99), but it is NOT a
  "width axis" (corrected 2026-06-18).** The outlier is dominated by the
  Marchenko–Pastur dimensionality effect (`d_head=256` → Gaussian null 0.160).
  Null-corrected (real − null) it is 0.412 vs. the d_head=64 cluster's
  0.437–0.591 — only marginally below, residual smaller than the cluster's own
  spread. Not a width axis because: (1) no d_head gradient — pythia-1.4b (d=128)
  and 2.8b (d=80) sit *inside* the d=64 range, only the lone d=256 point is low;
  (2) within fixed d=64, more layers and more heads both *reduce* collapse
  (Spearman −0.79), yet pythia-1b is shallow + fewest-heads, which predicts the
  *opposite* sign; (3) the residual is most likely a measurement-comparability
  limit of VE@8 at d=256/8-heads. The earlier "wide heads buy back capacity"
  framing was an overclaim. See `../width_axis_check.py` / `.png`.
- **Gaussian null baselines confirm a Marchenko–Pastur prediction exactly.**
  VE@r's Gaussian null is a function of `c = n/d` (n=128 tokens fixed) and
  tracks `d_head` monotonically: 0.294 (d_head=64) → 0.262 (d_head=80) →
  0.212 (d_head=128, the `c=1` rank-deficiency transition) → 0.160
  (d_head=256). See [`../../drafts/paper1_outline.md`](../../drafts/paper1_outline.md)
  for why this matters as an appendix sanity-check figure.
- **Content vs. marginal decomposition (real − shuffle vs. shuffle −
  Gaussian) grows with scale here too**: content effect 0.066 (160m) →
  0.147 (410m) → ~0.20 (1b/1.4b) → 0.214 (2.8b). Pythia-160m's apparent
  low-rank collapse is almost entirely a marginal-distribution (outlier
  key-norm) artifact, not genuine token-order structure — a real caveat on
  the smallest model's claim.
- **CV-vs-sink-share correlation strength decays with scale**, unlike
  GPT-2 where it stays strong: gpt2-xl r=0.70 down to pythia-2.8b r=0.07.
  Worth a line in §4, not evidence of a sign flip (an earlier, since-rerun
  notebook produced an apparent sign reversal that didn't reproduce here).
- **Onset depth (mean max-attn-share > 0.3) ranges 17–33%**, with
  pythia-2.8b transitioning earliest (9% at the stricter 0.5 threshold used
  in `calibrate_pstar.py`) — consistent with the outline's prediction that
  larger models transition earlier, though the P* calibration shows this
  doesn't reduce to a single predictive threshold across the whole family.

See [`../calibrate_pstar.py`](../calibrate_pstar.py) for the cross-model
threshold test (T9) and [`../two_seed/README.md`](../two_seed/README.md) for
the causal follow-up isolating direction from geometry on pythia-160m.
