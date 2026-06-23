# All Routes Lead to Collapse

Code and data for the paper **All Routes Lead to Collapse** by K. R. Balasubramanian.

> Attention sinks, representation collapse, and norm stratification are usually treated as
> transformer-specific pathologies. We show they are not specific to attention: they are what
> *content-based routing* does under a fixed, norm-blind similarity metric, and they appear on any
> routing axis. A reframing identity exposes the metric; we then find the same compensation
> signature across five routers over four axes — tokens, nodes, time, and depth — and two
> within-model ablations show the routing mechanism *causes* it. What varies is the form, set by
> each router's positional brake; the mechanism does not.

**Paper:** [arXiv:2606.22325](https://arxiv.org/abs/2606.22325) (cs.LG).

## What's here

Per-architecture experiments behind the paper. Each folder has its own README with the protocol
and findings.

| Folder | Routing axis | What it measures |
|---|---|---|
| `experiments/gpt2`, `experiments/pythia` | tokens (nine pretrained transformers) | key-norm coefficient of variation, low-rank key geometry against Gaussian and shuffle nulls, routing-concentration onset |
| `experiments/gat` | graph nodes | GAT versus a depth- and width-matched GCN oversmoothing control on WebKB graphs |
| `experiments/mamba` | time (selective state space) | hidden-attention reconstruction and the Δ-freeze causal ablation |
| `experiments/rwkv` | time (recurrent mixer) | the decay carry-sweep ablation (content-versus-position dial) |
| `experiments/attnres` | depth (attention residuals) | depth-routing concentration and the recency-bias offset |
| `experiments/two_seed` | — | direction-versus-geometry control across training seeds |

Final per-model transformer results are in `experiments/data/json/`. Two auxiliary analyses are
also included: `experiments/calibrate_pstar.py` and `experiments/width_axis_check.py`.

## Reproducing

The notebooks are written for Google Colab; a free T4 is enough, since the pretrained-model
experiments are inference-only. Open the notebook for an architecture and run it top to bottom —
results are written out as JSON. The GAT and two-seed experiments train small models from scratch
in the notebook.

## Citation

```bibtex
@misc{balasubramanian2026routesleadcollapse,
      title={All Routes Lead to Collapse},
      author={K. R. Balasubramanian},
      year={2026},
      eprint={2606.22325},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.22325},
}
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
