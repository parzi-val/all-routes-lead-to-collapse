"""T9 — P* Calibration: make attractor pressure threshold predictive, not tautological.

Calibration set (clean models, no norm explosion):
  GPT-2 small (12L), GPT-2 medium (24L), Pythia 160m (12L), Pythia 1b (16L)

Validation set (held-out, includes problematic cases):
  GPT-2 large (36L), GPT-2 XL (48L), Pythia 410m (24L), Pythia 1.4b (24L), Pythia 2.8b (32L)

Three candidate predictors — all INDEPENDENT of max_attn_share (no circularity):
  cv       : mean(norm_cv[l, :]) across heads — key diversity pressure
  ve1pre   : var_explained[l, 0] (GPT-2) or ve_pre[l, 0] (Pythia) — geometric collapse
  cv_ve1   : cv × ve1pre — combined diversity × collapse signal

Ground-truth transition L* per model:
  First layer where mean(max_attn_share[l, :]) > SINK_THRESH

Verdict rule:
  Valid MAE ≤ 2 layers  →  predictor is genuinely predictive, keep the P* framing
  Valid MAE  > 2 layers  →  descriptive only; remove threshold claim from the paper
"""

import json
import sys
from pathlib import Path

import numpy as np

# ── Paths & constants ─────────────────────────────────────────────────────────

DATA_DIR    = Path(__file__).parent / "data" / "json"
RESULTS_DIR = Path(__file__).parent / "data" / "results"

MODELS = {
    "gpt2-small":  {"file": "experiment1_gpt2-small.json",  "family": "gpt2"},
    "gpt2-medium": {"file": "experiment1_gpt2-medium.json", "family": "gpt2"},
    "gpt2-large":  {"file": "experiment1_gpt2-large.json",  "family": "gpt2"},
    "gpt2-xl":     {"file": "experiment1_gpt2-xl.json",     "family": "gpt2"},
    "pythia-160m": {"file": "experiment1_pythia-160m.json", "family": "pythia"},
    "pythia-410m": {"file": "experiment1_pythia-410m.json", "family": "pythia"},
    "pythia-1b":   {"file": "experiment1_pythia-1b.json",   "family": "pythia"},
    "pythia-1.4b": {"file": "experiment1_pythia-1.4b.json", "family": "pythia"},
    "pythia-2.8b": {"file": "experiment1_pythia-2.8b.json", "family": "pythia"},
}

CALIB_SET = {"gpt2-small", "gpt2-medium", "pythia-160m", "pythia-1b"}
VALID_SET  = {"gpt2-large", "gpt2-xl", "pythia-410m", "pythia-1.4b", "pythia-2.8b"}

SINK_THRESH   = 0.5   # mean max_share > this → transition has occurred
P_STAR_GRID   = np.linspace(0.005, 0.80, 1000)
MAE_THRESHOLD = 2.0   # layers; claim is "predictive" if valid MAE ≤ this


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_json(name: str) -> dict:
    path = DATA_DIR / MODELS[name]["family"] / MODELS[name]["file"]
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    for key, val in d.items():
        if isinstance(val, list) and key not in ("ranks", "correlations"):
            d[key] = np.array(val)
    return d


def ve1pre(d: dict, family: str) -> np.ndarray:
    """VE@r=1 per layer: pre-RoPE for Pythia, single-SVD for GPT-2."""
    if family == "pythia" and "ve_pre" in d:
        return d["ve_pre"][:, 0]
    return d["var_explained"][:, 0]


def build_features(name: str, d: dict) -> dict:
    family = MODELS[name]["family"]
    cv    = d["norm_cv"].mean(axis=1)
    ve1   = ve1pre(d, family)
    share = d["max_attn_share"].mean(axis=1)
    n     = d["norm_cv"].shape[0]

    # Ground-truth transition: first l where mean max_share > SINK_THRESH
    hits = np.where(share > SINK_THRESH)[0]
    L_star = int(hits[0]) if len(hits) > 0 else None

    return {
        "name":     name,
        "n_layers": n,
        "cv":       cv,
        "ve1pre":   ve1,
        "cv_ve1":   cv * ve1,
        "share":    share,
        "L_star":   L_star,
    }


def first_crossing(series: np.ndarray, threshold: float) -> int | None:
    hits = np.where(series > threshold)[0]
    return int(hits[0]) if len(hits) > 0 else None


# ── Calibration & evaluation ──────────────────────────────────────────────────

def calibrate_median(feats_calib: list[dict], predictor: str) -> float:
    """P* = median of P(L*) across calibration models."""
    vals = [f[predictor][f["L_star"]] for f in feats_calib if f["L_star"] is not None]
    return float(np.median(vals))


def calibrate_grid(feats_calib: list[dict], predictor: str) -> tuple[float, float]:
    """P* = grid-search minimiser of MAE on calibration set. Returns (p_star, mae)."""
    best_mae, best_p = float("inf"), 0.0
    for p in P_STAR_GRID:
        errs = []
        for f in feats_calib:
            if f["L_star"] is None:
                continue
            pred = first_crossing(f[predictor], p)
            if pred is not None:
                errs.append(abs(pred - f["L_star"]))
        if errs:
            mae = float(np.mean(errs))
            if mae < best_mae:
                best_mae, best_p = mae, p
    return best_p, best_mae


def evaluate(feats: list[dict], predictor: str, p_star: float) -> list[dict]:
    rows = []
    for f in feats:
        pred   = first_crossing(f[predictor], p_star)
        actual = f["L_star"]
        err    = abs(pred - actual) if (pred is not None and actual is not None) else None
        rows.append({
            "model":    f["name"],
            "n_layers": f["n_layers"],
            "L_star":   actual,
            "L_pred":   pred,
            "error":    err,
            "frac_err": err / f["n_layers"] if err is not None else None,
        })
    return rows


# ── Display helpers ───────────────────────────────────────────────────────────

def fmt_row(r: dict, split_tag: str) -> str:
    n  = r["n_layers"]
    a  = str(r["L_star"]) if r["L_star"] is not None else "—"
    p  = str(r["L_pred"]) if r["L_pred"]  is not None else "—"
    if r["error"] is not None:
        e = f"Δ={r['error']:+d} ({r['frac_err']*100:+.0f}%)"
    elif r["L_star"] is None:
        e = "L* = N/A (no sink)"
    else:
        e = "pred = N/A (never crossed P*)"
    return f"  {split_tag} {r['model']:15s}  L*={a:>4} / {n:<2}  pred={p:>4}  {e}"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if not DATA_DIR.exists():
        print(f"Missing data directory: {DATA_DIR}")
        sys.exit(1)

    # Load available jsons; report missing ones
    all_feats: dict[str, dict] = {}
    missing: list[str] = []
    for name in MODELS:
        try:
            d = load_json(name)
            all_feats[name] = build_features(name, d)
        except FileNotFoundError:
            missing.append(name)

    if missing:
        print("Missing json files (re-run experiments/data/pkl conversion or re-fetch from Drive):\n")
        for name in missing:
            print(f"  {DATA_DIR / MODELS[name]['family'] / MODELS[name]['file']}")
        if len(missing) == len(MODELS):
            sys.exit(1)
        print()

    calib_feats = [all_feats[n] for n in CALIB_SET if n in all_feats]
    valid_feats  = [all_feats[n] for n in VALID_SET  if n in all_feats]

    print("=" * 72)
    print("T9 — P* CALIBRATION  (Semantic Gravity / Experiment 1)")
    print("=" * 72)

    print(f"\nTransition ground truth  (mean max_share > {SINK_THRESH}):\n")
    for name in list(CALIB_SET) + list(VALID_SET):
        if name not in all_feats:
            continue
        f   = all_feats[name]
        tag = "[CALIB]" if name in CALIB_SET else "[VALID]"
        pct = f"{f['L_star'] / f['n_layers'] * 100:.0f}%" if f["L_star"] is not None else "none"
        print(f"  {tag} {name:15s}  L* = {str(f['L_star']):>4} / {f['n_layers']:2d}  ({pct} depth)")

    print("\n" + "─" * 72)
    print("PREDICTOR COMPARISON")
    print("─" * 72)

    summary_rows = []
    predictor_details = []

    for predictor in ["cv", "ve1pre", "cv_ve1"]:
        p_med  = calibrate_median(calib_feats, predictor)
        p_grid, grid_mae = calibrate_grid(calib_feats, predictor)

        # Evaluate with MEDIAN-calibrated P* (conservative, method-independent)
        calib_results = evaluate(calib_feats, predictor, p_med)
        valid_results  = evaluate(valid_feats,  predictor, p_med)

        calib_errors = [r["error"] for r in calib_results if r["error"] is not None]
        valid_errors  = [r["error"] for r in valid_results  if r["error"] is not None]
        calib_mae = float(np.mean(calib_errors)) if calib_errors else float("nan")
        valid_mae  = float(np.mean(valid_errors))  if valid_errors  else float("nan")

        print(f"\nPredictor: {predictor}")
        print(f"  Median-calibrated P* = {p_med:.4f}   |   Grid-optimal P* = {p_grid:.4f} (calib MAE={grid_mae:.2f}L)")
        print(f"  Calib MAE = {calib_mae:.2f} L  |  Valid MAE = {valid_mae:.2f} L")
        print()
        for r in calib_results:
            print(fmt_row(r, "[C]"))
        for r in valid_results:
            print(fmt_row(r, "[V]"))

        summary_rows.append((predictor, p_med, calib_mae, valid_mae))
        predictor_details.append({
            "predictor":     predictor,
            "p_star_median": p_med,
            "p_star_grid":   p_grid,
            "grid_calib_mae": grid_mae,
            "calib_mae":     calib_mae,
            "valid_mae":     valid_mae,
            "calib_rows":    calib_results,
            "valid_rows":    valid_results,
        })

    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    best = min(summary_rows, key=lambda x: x[3])  # by valid MAE
    pred, p_star, c_mae, v_mae = best
    if v_mae <= MAE_THRESHOLD:
        verdict = (f"PREDICTIVE — '{pred}' with P*={p_star:.4f} generalises out-of-sample "
                   f"(valid MAE={v_mae:.2f}L ≤ {MAE_THRESHOLD}L).\n"
                   f"  Paper claim: 'Transition completes at the first layer where {pred}(l) > {p_star:.3f}.'")
    else:
        verdict = (f"DESCRIPTIVE ONLY — best predictor '{pred}' has valid MAE={v_mae:.2f}L > {MAE_THRESHOLD}L.\n"
                   f"  Paper fix: remove the P* threshold claim; describe P(l) as a post-hoc summary.\n"
                   f"  If you want to keep the claim, restrict scope to the calibration architectures only.")
    print(f"\n  {verdict}\n")

    # Summary table
    print("─" * 72)
    print(f"  {'Predictor':10s}  {'P*':>8}  {'Calib MAE':>10}  {'Valid MAE':>10}  {'Verdict':>12}")
    print(f"  {'─'*10}  {'─'*8}  {'─'*10}  {'─'*10}  {'─'*12}")
    for row_pred, row_p_star, row_c_mae, row_v_mae in summary_rows:
        ok = "predictive" if row_v_mae <= MAE_THRESHOLD else "descriptive"
        print(f"  {row_pred:10s}  {row_p_star:8.4f}  {row_c_mae:10.2f}  {row_v_mae:10.2f}  {ok:>12}")

    # ── Save structured results ────────────────────────────────────────────────
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ground_truth = {
        name: {
            "L_star":   f["L_star"],
            "n_layers": f["n_layers"],
            "split":    "calib" if name in CALIB_SET else "valid",
        }
        for name, f in all_feats.items()
    }
    out = {
        "sink_thresh":   SINK_THRESH,
        "mae_threshold": MAE_THRESHOLD,
        "ground_truth":  ground_truth,
        "predictors":    predictor_details,
        "verdict": {
            "best_predictor": pred,
            "p_star":         p_star,
            "calib_mae":      c_mae,
            "valid_mae":      v_mae,
            "predictive":     v_mae <= MAE_THRESHOLD,
            "text":           verdict,
        },
    }
    out_path = RESULTS_DIR / "calibrate_pstar_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
