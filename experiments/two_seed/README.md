# Two-Seed Attractor Experiment

Causal follow-up to Experiment 1. The correlational result ("attractor
geometry forms near 25% depth") doesn't tell you whether the specific
attractor *direction* is structural (forced by the architecture/task) or
contingent (an accident of training noise). This experiment separates the
two using PolyPythia seed variants of pythia-160m, which share architecture
and training data but differ in exactly one randomness source each.

## The three runs

Each notebook is the template with a single-line change to `MODEL_B`
(Cell 3 / `cell-03`):

| Notebook | `MODEL_B` | Isolates |
|---|---|---|
| `two_seed_weight_seed2.ipynb` | `EleutherAI/pythia-160m-weight-seed2` | weight-init noise only (data order fixed) |
| `two_seed_data_seed1.ipynb`   | `EleutherAI/pythia-160m-data-seed1`   | data-order noise only (weight init fixed) |
| `two_seed_full_seed1.ipynb`   | `EleutherAI/pythia-160m-seed1`        | both vary — strongest test, can't separate the two factors |

`MODEL_A` is always the base `EleutherAI/pythia-160m` checkpoint.

## What's measured

For each layer: canonical angles between the top-8 PCA subspaces of
pre-RoPE keys (direction comparison), and `|ΔVE@r=8|` plus `|Δmax_share|`
between seed A and seed B (geometry comparison). Pre-registered prediction:
attractor **direction** should differ across seeds (symmetry broken by
randomness) while attractor **geometry** should match (a structural
consequence of the flat-metric mismatch, not of any particular seed).

## Results (`results_json/`)

| Run | Mean angle, layers 0–2 | Mean angle, layers 7–11 | Max \|ΔVE@8\| |
|---|---|---|---|
| weight-seed2 | ~37° | ~58° | 0.016 |
| data-seed1   | ~40° | ~58° | 0.084 |
| full-seed1   | ~58° | ~70° | 0.099 |

- **Geometry matches across all three conditions** — `|ΔVE@8|` stays small
  (≤0.10) throughout, confirming the structural half of the prediction:
  attractor geometry is not seed-dependent.
- **Direction is not seed-invariant under any condition, including
  data-order alone.** The original theory predicted data-seed should give
  *smaller* angles than weight-seed (data order "shouldn't" break
  directional symmetry) — the data here doesn't support that: data-seed1's
  angles are comparable to, and in several layers larger than,
  weight-seed2's. Both noise sources break attractor direction. This is
  the finding behind `tasks.md` T4 — the mechanistic note needs a
  paragraph on data order shaping which correlations get reinforced in
  early gradient steps, not just weight init.
- **full-seed1 (both vary) shows uniformly larger angles even before the
  25% transition** (~58° at layers 0–2, vs. ~37–40° for the single-factor
  runs) — the two noise sources compound rather than one dominating.

See [`../../drafts/paper1_outline.md`](../../drafts/paper1_outline.md) §6 for
how this is written up, and Cell 3 (`cell-03`) of any of the three notebooks
for the full PolyPythia seed-variant naming convention if more seeds are
needed later (e.g. weight-seed3, data-seed2, for a non-cherry-picked
replicate).
