# Experiment 1 (Mamba variant) — Does the Attractor Reach State-Space Models?

The hardest test of the mechanistic note's §8 generality claim. Mamba has **no
Q/K/V and no softmax attention** — so "key norm CV" and "max attention share"
don't literally exist. We recover an attention-like object (Track A) *and* measure
Mamba-native routing variables directly (Track B), then use a within-model
**ablation** to pin down what causes any concentration we find.

Notebook: `experiment1_mamba_130m_explore.ipynb` (executed, with outputs). Scale copies (`_370m_`, `_790m_`, `_1.4b_`) are config-only swaps for the scale ladder (T14b).
Model: `state-spaces/mamba-130m-hf` (24 layers, d_inner 1536, d_state N=16, dt_rank 48).
Data: WikiText-103 validation, 16 sequences × 128 tokens.

## Setup gotcha
The notebook depends on HF's `MambaMixer.slow_forward` so the per-step SSM
internals (Δ, B, C) are visible to forward hooks. **Do not install `mamba-ssm` /
`causal-conv1d`** — the fused CUDA kernel hides them. Cell 5 warns if it detects
the fast path.

## The mapping

A Mamba selective-SSM channel unrolls to a causal, data-controlled linear
operator (Ali, Zimerman & Wolf 2024, *The Hidden Attention of Mamba Models*):

  y[t,i] = sum_{s<=t} alpha_i[t,s] u[s,i],
  alpha_i[t,s] = sum_n C[t,n] (prod_{k=s+1..t} exp(delta[k,i] A[i,n])) (delta[s,i] B[s,n])

| Transformer | Mamba analogue |
|---|---|
| query q_t | C_t |
| key k_s | **Bbar_s = delta_s · B_s** (effective key — the discretized input projection) |
| value v_s | u_s (post-conv hidden state being mixed) |
| key norm (A4) | ‖Bbar_s‖ = delta_s·‖B_s‖ — **delta is the per-position key-norm knob** |
| max attention share | column concentration of alpha_i |

The reconstruction is verified: alpha's diagonal equals the analytic `C_t·Bbar_t`
(the s=t empty-product case), it's causal/lower-triangular, and log-cumsum-stable.

## Findings (mamba-130m)

**The attractor signature exists, but with a different depth profile than
transformers.** Hidden-attention column concentration is near-uniform early
(mean ~0.056 over L1–7, vs. 1/128≈0.008 uniform), humps mid-late, peaks at
**L17 (≈71% depth, max_share 0.31)**, then collapses in the final layers
(L23 = 0.029). The attention maps make this visual: local-diagonal (early) →
**vertical stripes = sinks** (mid) → diagonal again (late). So the **~25%-depth
onset does NOT generalize** — Mamba's onset is late — but routing concentration
itself does appear.

**The ablation is the decisive result — concentration is Δ-selectivity-driven.**
Recomputing alpha with Δ frozen to its per-position mean (`delta_const`, removes
Δ-selectivity but keeps input-dependent B/C) **flattens the concentration
entirely**: it sits at 0.019–0.048 across *all* depths with no hump. Freezing
B/C too (`full_const`, S4-like) drops it to ~0.01 (essentially uniform). At the
L17 peak: real 0.331, delta_const 0.048, full_const 0.014. So
`real >> delta_const >> full_const`, and `delta_const` has **no depth structure
at all** — the mid-late attractor is caused by the Δ-selectivity mechanism
specifically, not generic recurrence decay. This is a *within-model causal*
result, stronger than the correlational evidence available for transformers.

**The norm decomposition (A4) tells the same story from the other side.** The
effective-key-norm CV (`Bbar = Δ·B`) spikes to **3.96 at L17** — tracking the
attention-concentration peak almost exactly, and collapsing at the final layers
alongside it. The *static* key-norm CV (`B` alone) stays flat at ~0.65
throughout. So the norm stratification that drives routing lives entirely in Δ,
not in B — the architecture makes **"norm stratification as a routing-control
signal" literal**, since the effective key norm *is* Δ·‖B‖. (A4 baseline: a
random 16-dim cloud has norm CV ≈ 0.18; static B at ~0.65 is 3–4× that, so A4 is
violated everywhere, but the routing-coupled, depth-humped version is the Δ-norm.)

**Supporting signals all agree.** Δ-selectivity Gini (Track B, computed on all
1536 channels) humps mid-late independently. B selection-vector low-rank VE@8
clears its Gaussian null at every layer (real 0.75–0.99 vs null ~0.65) — low-rank
geometry throughout, though flat with depth. Four independent measures
(hidden-attn max-share, Δ-Gini, effective-key-norm CV, operator VE@8) converge on
the same hump-then-collapse profile; the ablation + norm decomposition pin the
cause to Δ.

**Final-layer collapse echoes a transformer finding.** L21–23 crater on every
metric (maps go diagonal) — the same "last layers stop routing, switch to
readout" effect seen in gpt2-large/xl's last-layer sink-share drop.

## Bottom line

The **mechanism generalizes, the form is architecture-dependent.** Routing
concentration, low-rank selection geometry, and norm-stratification-as-control
all appear in Mamba and are caused by its selectivity (Δ) mechanism — but the
onset is late (~70% depth, not ~25%) and the concentration is weaker in absolute
terms than transformer attention. The attractor is not a softmax artifact; it's
what a learned routing mechanism does under capacity pressure, with the specific
depth signature set by the architecture.

## Caveats
- Single model, single dataset — exploratory, not a scaling claim. (mamba-370m /
  790m / 1.4b are `MODEL_NAME` swaps in the config cell for a scale ladder.)
- d_state N=16, so the key analogue is low-dim — VE@r is only meaningful relative
  to its Gaussian null (Marchenko–Pastur: n=128, d=16, c=8, deep rank-deficient).
- Absolute max_share is low (peak 0.31 ≈ 40× uniform, but far from transformer
  0.5–0.7). The robust claim is the *shape* and the *ablation*, not the magnitude.

See [`../../info/project_summary.md`](../../info/project_summary.md) §14 and
[`../gat/README.md`](../gat/README.md) for the other cross-architecture test.
