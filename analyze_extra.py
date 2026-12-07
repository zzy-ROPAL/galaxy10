"""Follow-up analyses that probe the remaining confounders of the H1 comparison.

Three questions, each written to results/summary/extra/:

1. Learning rate (lr_sweep.csv, lr_selected.csv, lr_sweep.png)
   All deep models shared lr = 1e-4. Was that unfair to some architecture? For each model we compare
   lr in {3e-5, 1e-4, 3e-4} on seed 0, pick the best by VALIDATION macro F1 (never test), and report
   the test metrics of the selected setting. Question: does the ViT-S/16 vs ResNet-50 gap survive
   when each model gets its own best learning rate?

2. Training length (ep30_models.csv, ep30_h1_tests.csv)
   Several ViT runs reached their best epoch at the 20-epoch cap. The global / local ablation pair is
   retrained for up to 30 epochs (patience 8). Question: is "no difference" an artefact of
   under-training?

3. Galaxy distance / apparent size (redshift_strata.csv, redshift_strata.png)
   "Evidence far from the centre" depends on how large the galaxy appears. Test images are split
   into redshift tertiles (higher redshift = farther = smaller on the sky). Question: does global
   attention help on nearby, large galaxies even if it does not help on average?
   Uses seed-averaged test probabilities; images with missing or non-positive redshift are excluded.

Usage:  python analyze_extra.py [--root .]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from galaxy_eval import CLASSES, load_split_indices, save_csv

LR_MODELS = ["resnet50", "vit_s16", "convnext_t", "swin_t"]
LR_TAGS = {"lr3e-5": 3e-5, "": 1e-4, "lr3e-4": 3e-4}
EP30_PAIR = ("vit_s16_avg_ep30", "vit_s16_local3_ep30")
STRATA_MODELS = ["vit_s16_avg", "vit_s16_local3", "vit_s16", "resnet50", "convnext_t", "swin_t"]
STRATA_PAIRS = [("vit_s16_avg", "vit_s16_local3"), ("vit_s16", "resnet50")]
PALETTE = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#5f5f5f"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(p):
    return json.loads(Path(p).read_text())


def run_dirs(deep, key):
    return sorted(d for d in (deep / key).glob("seed*") if (d / "test_metrics.json").exists())


def lr_analysis(deep, out):
    rows, selected = [], []
    for m in LR_MODELS:
        cand = []
        for tag, lr in LR_TAGS.items():
            d = deep / (m + (f"_{tag}" if tag else "")) / "seed0"
            if not (d / "test_metrics.json").exists():
                continue
            run, test = load(d / "run.json"), load(d / "test_metrics.json")
            r = {"model": m, "lr": lr, "best_val_macro_f1": round(run["best_val_macro_f1"], 4),
                 "best_epoch": run["best_epoch"], "test_macro_f1": round(test["macro_f1"], 4),
                 "test_recall_disturbed": round(test["per_class"][0]["recall"], 4),
                 "test_recall_merging": round(test["per_class"][1]["recall"], 4),
                 "test_pr_auc_disturbed": round(test["per_class"][0]["pr_auc"], 4),
                 "test_pr_auc_merging": round(test["per_class"][1]["pr_auc"], 4)}
            rows.append(r)
            cand.append(r)
        if cand:
            best = max(cand, key=lambda r: r["best_val_macro_f1"])
            selected.append({**best, "n_lrs_tried": len(cand), "selected_by": "validation macro F1"})
    if not rows:
        print("lr sweep: no runs found, skipped")
        return
    save_csv(out / "lr_sweep.csv", rows)
    save_csv(out / "lr_selected.csv", selected)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for j, m in enumerate(LR_MODELS):
        rr = sorted([r for r in rows if r["model"] == m], key=lambda r: r["lr"])
        if rr:
            ax.plot([r["lr"] for r in rr], [r["best_val_macro_f1"] for r in rr], "-o", color=PALETTE[j], lw=2, label=m)
    ax.set_xscale("log")
    ax.set(xlabel="Learning rate", ylabel="Validation macro F1 (seed 0)", title="Learning-rate sensitivity")
    ax.legend(frameon=False)
    fig.savefig(out / "lr_sweep.png")
    plt.close(fig)
    print("lr sweep:", [(s["model"], s["lr"], s["test_macro_f1"]) for s in selected])


def ep30_analysis(deep, out):
    import summarize_results as S
    keys = [k for k in EP30_PAIR if run_dirs(deep, k)]
    if len(keys) < 2:
        print("ep30: runs not found, skipped")
        return
    models = {}
    rows = []
    for k in keys:
        runs = []
        for d in run_dirs(deep, k):
            run, test = load(d / "run.json"), load(d / "test_metrics.json")
            runs.append({"seed": int(d.name[4:]), "run": run, "dir": d, "test": test})
            rows.append({"model": k, "seed": run["seed"], "best_epoch": run["best_epoch"], "epochs_run": run["epochs_run"],
                         "test_macro_f1": round(test["macro_f1"], 4),
                         "test_recall_disturbed": round(test["per_class"][0]["recall"], 4),
                         "test_recall_merging": round(test["per_class"][1]["recall"], 4)})
        models[k] = {"kind": "deep", "runs": runs}
    save_csv(out / "ep30_models.csv", rows)
    S.PAIRS = [(EP30_PAIR[0], EP30_PAIR[1], "same ViT, global vs 3x3 local attention, trained up to 30 epochs")]
    save_csv(out / "ep30_h1_tests.csv", S.h1_tests(models))
    print("ep30:", [(r["model"], r["seed"], r["best_epoch"], r["test_macro_f1"]) for r in rows])


def seed_avg(deep, key):
    P, ids, y = [], None, None
    for d in run_dirs(deep, key):
        p = np.load(d / "test_predictions.npz")
        o = np.argsort(p["original_indices"])
        if ids is None:
            ids, y = p["original_indices"][o], p["y"][o]
        P.append(p["proba"][o])
    return (ids, y, np.mean(P, 0)) if P else (None, None, None)


def redshift_analysis(root, deep, out, n_boot=2000):
    import h5py
    h5 = root / "data/raw/Galaxy10_DECals_NoDuplicated.h5"
    if not h5.exists():
        print("redshift: HDF5 not found, skipped")
        return
    with h5py.File(h5, "r") as f:
        z_all = f["redshift"][:].astype(float)
    preds = {m: seed_avg(deep, m) for m in STRATA_MODELS}
    preds = {m: v for m, v in preds.items() if v[0] is not None}
    if not preds:
        print("redshift: no test predictions found (they are not in git; run on the training machine), skipped")
        return
    ids, y, _ = next(iter(preds.values()))
    z = z_all[ids]
    ok = np.isfinite(z) & (z > 0)
    edges = np.quantile(z[ok], [0, 1 / 3, 2 / 3, 1])
    bins = np.full(len(z), -1)
    bins[ok] = np.clip(np.searchsorted(edges, z[ok], side="right") - 1, 0, 2)
    names = [f"near (z {edges[0]:.3f}-{edges[1]:.3f})", f"middle (z {edges[1]:.3f}-{edges[2]:.3f})",
             f"far (z {edges[2]:.3f}-{edges[3]:.3f})"]
    rows = []
    for m, (mi, my, P) in preds.items():
        assert np.array_equal(mi, ids)
        pred = P.argmax(1)
        for b in range(3):
            for c in (0, 1):
                sel = (bins == b) & (y == c)
                rows.append({"model": m, "stratum": names[b], "class": CLASSES[c], "n": int(sel.sum()),
                             "recall": round(float((pred[sel] == c).mean()), 4) if sel.any() else ""})
    save_csv(out / "redshift_strata.csv", rows)
    rng = np.random.default_rng(0)
    tests = []
    for a, b2 in STRATA_PAIRS:
        if a not in preds or b2 not in preds:
            continue
        pa, pb = preds[a][2].argmax(1), preds[b2][2].argmax(1)
        for b in range(3):
            for c in (0, 1):
                idx = np.where((bins == b) & (y == c))[0]
                if len(idx) < 5:
                    continue
                d = float((pa[idx] == c).mean() - (pb[idx] == c).mean())
                boots = [((pa[s] == c).mean() - (pb[s] == c).mean()) for s in
                         (rng.choice(idx, len(idx)) for _ in range(n_boot))]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                tests.append({"A": a, "B": b2, "stratum": names[b], "class": CLASSES[c], "n": len(idx),
                              "recall_diff": round(d, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
                              "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    save_csv(out / "redshift_tests.csv", tests)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, c in zip(axes, (0, 1)):
        for j, m in enumerate([m for m in STRATA_MODELS if m in preds]):
            v = [next(r["recall"] for r in rows if r["model"] == m and r["stratum"] == names[b] and r["class"] == CLASSES[c])
                 for b in range(3)]
            v = [np.nan if x == "" else x for x in v]
            ax.plot(range(3), v, marker="o", lw=2, color=PALETTE[j], label=m, ls="--" if m == "vit_s16_local3" else "-")
        ax.set_xticks(range(3), ["near", "middle", "far"])
        ax.set(title=f"{CLASSES[c]} recall by redshift tertile", xlabel="Distance (redshift tertile)")
    axes[0].set_ylabel("Test recall (seed-averaged)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(out / "redshift_strata.png")
    plt.close(fig)
    print("redshift: excluded", int((~ok).sum()), "test images without a positive redshift; tertile edges", np.round(edges, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()
    root = a.root.resolve()
    deep = root / "results/deep"
    out = root / "results/summary/extra"
    out.mkdir(parents=True, exist_ok=True)
    lr_analysis(deep, out)
    ep30_analysis(deep, out)
    redshift_analysis(root, deep, out)


if __name__ == "__main__":
    main()
