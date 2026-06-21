# Experiment 1 (graph variant) — Geometric Assumptions in a Graph Attention Network

Out-of-family test of the attractor hypothesis: does the same low-rank
collapse + norm stratification + attention concentration appear in graph
attention, where "depth" = GNN layers and "tokens" = graph nodes? GAT has
real softmax attention (over graph neighbors instead of a token sequence),
so most of Experiment 1's metrics port over directly.

## Mapping from the sequence-model experiments

| Sequence-model concept | Graph-model analogue |
|---|---|
| Key vector at position j | `conv.lin(x)[j]` — projected source-node feature |
| Attention weight (query i, key j) | `alpha` for edge (j→i), softmax over node i's incoming edges |
| Max attention share | Total attention a node absorbs **as a source** across all its neighbors' queries, normalized by total graph attention mass |
| Sequence position | Node index (no intrinsic order) |
| RoPE / positional encoding | None |

## Two graph-specific methodology notes

1. **The shuffle null is meaningless for node sets** and was dropped. VE@r
   is computed from pairwise distances among the *set* of key vectors;
   permuting which node owns which vector leaves the set unchanged, so
   shuffle-null VE is identical to real VE by construction. Only the
   Gaussian null is reported.
2. **GNN depth-collapse is confounded with oversmoothing** — a known,
   already-explained effect (Li et al. 2018; Oono & Suzuki 2020) where
   repeated graph convolution drives node embeddings toward a shared
   low-rank subspace regardless of the attention metric. To isolate what's
   attributable to learned attention, the notebook trains a **GCN control**
   (identical depth/width/residual structure, fixed
   symmetric-normalized-adjacency aggregation, no learned attention) and
   reports the GAT-vs-GCN differential, not GAT alone.

## Setup

Cornell (WebKB heterophilic node classification): 183 nodes, 1703 features,
5 classes, 298 edges. 6 GAT/GCN layers, hidden=64, 8 heads (GAT), residual
connections (to go deeper than the 2–4 layers typical for GNNs before
oversmoothing collapses accuracy), split 0 of the 10 standard WebKB splits.
Models trained from scratch in-notebook (seconds on CPU) — unlike the
sequence-model experiments there is no pretrained GAT checkpoint to load.
Switch `DATASET_NAME` in Cell 3 to `Wisconsin` or `Texas` for the other
WebKB graphs.

## Findings (Cornell, split 0)

**The depth-collapse is real and substantially attention-specific.** GAT
VE@4 climbs 0.91 → 0.998 across 6 layers; the GCN control also oversmooths
(0.60 → 0.85) but consistently *less*, with a +0.28 mean VE@4 differential
(largest early, +0.41 at layer 1). Oversmoothing explains part of the
collapse — but GAT collapses past where fixed-weight aggregation lands, in
the direction the attractor hypothesis predicts.

**Norm stratification (A4 violation) is almost entirely attention-specific.**
GAT key-norm CV climbs 0.32 → 0.82 with depth; the GCN control stays flat
and low (0.30 → 0.38). Under fixed-weight aggregation the A4 violation
barely happens at all — a second independent line of evidence, separate from
the VE differential, pointing the same way.

**GAT is also the better model** (test acc 0.622 vs. GCN 0.405) — the model
doing *more* geometric collapse is the one that classifies better,
consistent with "compensation enables routing" rather than collapse being
purely pathological.

**The persistent sink node is mostly graph topology, not emergent routing
(caveat).** The same node (57) is the top attention sink at every layer
0–5 — superficially a clean graph analogue of the sequence-model attention
sink. But node 57 has out-degree 93 vs. a graph mean of 1.6 (9× the
next-highest node); it is referenced by ~⅓ of all edges, so it is the
trivially-default attention target by structure, much as position 0 is
trivially reachable by every later token in a causal LM. Treat the
sink-*node identity* as largely structural. What is *not* structural: the
GCN sees the identical degree-93 hub (and its 1/√(dᵢdⱼ) normalization
actively suppresses hub dominance) yet shows neither the VE collapse nor
the norm-CV growth — so the concentration GAT exhibits is attributable to
learned attention, not the hub alone.

**Correlation caveat.** r(norm_cv, max_share) across the 6 layers is −0.65
(p=0.16, n=6) — not significant, and not over-read in either direction,
given the analogous correlation was retracted in the sequence-model results
(see `info/attractor_hypothesis_mechanistic_note.md` §5).

## Files

- `experiment1_gat_cornell.ipynb` — full notebook (executed, with outputs)
- `results/experiment1_gat_cornell.json` — per-layer GAT + GCN metrics, accuracies, differential
- `results/experiment1_gat_cornell.png` — 4-panel summary figure

(Scaled runs — Wisconsin, Texas — land in `results/` alongside these.)

See [`../../info/project_summary.md`](../../info/project_summary.md) for how
this fits the broader cross-architecture generality claim, and
[`../gpt2/README.md`](../gpt2/README.md) / [`../pythia/README.md`](../pythia/README.md)
for the sequence-model experiments this mirrors.
