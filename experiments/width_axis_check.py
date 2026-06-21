"""Is the 'width axis' (d_head -> weaker collapse) real, or just Marchenko-Pastur?

Plots collapse strength vs d_head across the 9 transformers, raw and null-corrected.
The Gaussian null VE@r itself drops with d_head (MP law), so raw VE@8-vs-d_head is
confounded; the honest test is (real VE@8 - Gaussian null) vs d_head. Reads from
experiments/data/json; no rerun. Saves width_axis_check.png + prints the numbers.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

J = Path(__file__).resolve().parent / "data" / "json"
MODELS = [
    ("gpt2-small", "gpt2/experiment1_gpt2-small.json"),
    ("gpt2-medium", "gpt2/experiment1_gpt2-medium.json"),
    ("gpt2-large", "gpt2/experiment1_gpt2-large.json"),
    ("gpt2-xl", "gpt2/experiment1_gpt2-xl.json"),
    ("pythia-160m", "pythia/experiment1_pythia-160m.json"),
    ("pythia-410m", "pythia/experiment1_pythia-410m.json"),
    ("pythia-1b", "pythia/experiment1_pythia-1b.json"),
    ("pythia-1.4b", "pythia/experiment1_pythia-1.4b.json"),
    ("pythia-2.8b", "pythia/experiment1_pythia-2.8b.json"),
]

rows = []
for name, f in MODELS:
    d = json.load(open(J / f, encoding="utf-8"))
    cfg = d["config"]; dh = cfg["d_model"] // cfg["n_heads"]; r8 = d["ranks"].index(8)
    ve = "var_explained" if "var_explained" in d else "ve_pre"
    real = np.array(d[ve])[:, r8].mean()
    null = np.array(d["gaussian_ve"])[:, r8].mean()
    ms = np.array(d["max_attn_share"]).mean(axis=1).mean()
    rows.append(dict(name=name, d_head=dh, real=real, null=null, corr=real - null, ms=ms))

dh = np.array([r["d_head"] for r in rows])
real = np.array([r["real"] for r in rows])
corr = np.array([r["corr"] for r in rows])
ms = np.array([r["ms"] for r in rows])

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, y, title, ylab in [
    (ax[0], real, "Raw VE@8 vs d_head\n(looks like a width axis...)", "VE@8 (raw)"),
    (ax[1], corr, "Null-corrected VE@8 vs d_head\n(...washes into the d_head=64 spread)", "VE@8 - Gaussian null"),
    (ax[2], ms, "Max attention share vs d_head\n(no width trend)", "mean max share"),
]:
    a.scatter(dh, y, s=60, color="steelblue", zorder=3)
    for r, yy in zip(rows, y):
        a.annotate(r["name"].replace("pythia-", "p").replace("gpt2-", "g"),
                   (r["d_head"], yy), fontsize=7, xytext=(4, 3), textcoords="offset points")
    # shade the d_head=64 cluster's range
    y64 = y[dh == 64]
    a.axhspan(y64.min(), y64.max(), xmin=0, xmax=1, color="gray", alpha=0.12,
              label="d_head=64 spread")
    a.set_xlabel("d_head"); a.set_ylabel(ylab); a.set_title(title, fontsize=10, fontweight="bold")
    a.legend(fontsize=8); a.grid(alpha=0.3)
fig.suptitle("Width axis check: the apparent d_head effect is mostly Marchenko-Pastur",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
out = Path(__file__).resolve().parent / "width_axis_check.png"
plt.savefig(out, dpi=140, bbox_inches="tight")
print("saved:", out)

print(f"\n{'model':13s}{'d_head':>7}{'rawVE8':>8}{'VE8-null':>10}{'maxshare':>10}")
for r in rows:
    print(f"{r['name']:13s}{r['d_head']:>7}{r['real']:>8.3f}{r['corr']:>10.3f}{r['ms']:>10.3f}")
y64 = corr[dh == 64]
print(f"\nnull-corrected: d_head=64 cluster spans {y64.min():.3f}-{y64.max():.3f}")
print(f"  wide models: 80->{corr[dh==80][0]:.3f}, 128->{corr[dh==128][0]:.3f}, 256->{corr[dh==256][0]:.3f}")
print("  verdict: wide models fall inside / barely below the d_head=64 spread -> width axis NOT distinguishable from MP-law.")
