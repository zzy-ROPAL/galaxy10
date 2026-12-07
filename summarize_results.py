"""Collect every finished run into report-ready tables, statistical tests and figures.

Reads results/classical/*/ and results/deep/<model>/seed*/ and writes results/summary/:
  main_table.csv          one row per model: test macro F1 / accuracy / balanced acc / macro AUC,
                          recall + PR-AUC for Disturbed and Merging, min class recall, params, time
                          (deep models: mean and std over seeds)
  per_class_recall.csv    model x class test recall (mean over seeds)
  h1_tests.csv            H1 comparisons (see PAIRS): per-seed paired t-test (course formula
                          T = mean(c) sqrt(K) / s, df = K-1) and paired bootstrap 95% CI on the test set
  occlusion_summary.csv   recall of Disturbed / Merging versus kept radius (if eval_occlusion.py was run)
  attention_distance_summary.csv  (if attention_distance.py was run)
  figures/*.png

Usage:  python summarize_results.py [--results results]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from galaxy_eval import CLASSES, save_csv

# (A, B, question answered).  A difference is reported as A - B.
PAIRS = [
    ("vit_s16", "resnet50", "global-attention ViT vs size-matched CNN"),
    ("swin_t", "convnext_t", "local-window Transformer vs size-matched CNN"),
    ("vit_s16", "swin_t", "global vs local-window attention (both Transformers)"),
    ("vit_s16_avg", "vit_s16_local3", "same ViT, global vs 3x3 local attention mask (cleanest ablation)"),
    ("vit_ti16", "resnet18", "small-size pair (size-scaling control)"),
    ("vit_s16_avg_ep30", "vit_s16_local3_ep30", "same ViT, global vs local 3x3, trained up to 30 epochs"),
]
# Categorical palette, fixed order (validated default palette from the dataviz guidance).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load_json(p):
    return json.loads(Path(p).read_text())


def collect(results):
    """Return {model_key: {"kind", "runs": [ {seed, run, test, val, dir} ]}}."""
    models = defaultdict(lambda: {"runs": []})
    for d in sorted((results / "classical").glob("*/")):
        if (d / "test_metrics.json").exists():
            models[d.name]["kind"] = "classical"
            models[d.name]["runs"].append({"seed": 0, "run": load_json(d / "best.json"), "dir": d,
                                           "test": load_json(d / "test_metrics.json")})
    for d in sorted((results / "deep").glob("*/seed*/")):
        if (d / "test_metrics.json").exists():
            key = d.parent.name
            models[key]["kind"] = "deep"
            models[key]["runs"].append({"seed": int(d.name[4:]), "run": load_json(d / "run.json"), "dir": d,
                                        "test": load_json(d / "test_metrics.json")})
    return dict(models)


def ms(values):
    v = np.array(values, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def main_table(models):
    rows = []
    for key, m in models.items():
        T = [r["test"] for r in m["runs"]]
        R = [r["run"] for r in m["runs"]]
        row = {"model": key, "kind": m["kind"], "n_runs": len(T),
               "family": R[0].get("family", "classical"),
               "params_M": round(R[0]["params_total"] / 1e6, 2) if "params_total" in R[0] else ""}
        metrics = {"macro_f1": [t["macro_f1"] for t in T], "accuracy": [t["accuracy"] for t in T],
                   "balanced_accuracy": [t["balanced_accuracy"] for t in T],
                   "macro_roc_auc": [t["macro_roc_auc_ovr"] for t in T],
                   "recall_disturbed": [t["per_class"][0]["recall"] for t in T],
                   "recall_merging": [t["per_class"][1]["recall"] for t in T],
                   "pr_auc_disturbed": [t["per_class"][0]["pr_auc"] for t in T],
                   "pr_auc_merging": [t["per_class"][1]["pr_auc"] for t in T],
                   "min_class_recall": [t["min_class_recall"] for t in T]}
        for k, v in metrics.items():
            mean, sd = ms(v)
            row[k] = round(mean, 4)
            row[k + "_std"] = round(sd, 4) if sd == sd else ""
        if m["kind"] == "deep":
            row["train_minutes"] = round(np.mean([r["train_seconds"] for r in R]) / 60, 1)
            row["best_epoch"] = round(np.mean([r["best_epoch"] for r in R]), 1)
        else:
            row["train_minutes"] = round((R[0]["grid_search_seconds"] + R[0]["refit_seconds"]) / 60, 1)
            row["best_params"] = json.dumps(R[0]["best_params"])
        rows.append(row)
    return sorted(rows, key=lambda r: -r["macro_f1"])


def seed_avg_proba(runs):
    preds = [np.load(r["dir"] / "test_predictions.npz") for r in runs]
    order = np.argsort(preds[0]["original_indices"])
    ids = preds[0]["original_indices"][order]
    P = []
    for p in preds:
        o = np.argsort(p["original_indices"])
        assert np.array_equal(p["original_indices"][o], ids)
        P.append(p["proba"][o])
    return ids, preds[0]["y"][order], np.mean(P, 0)


def recall_of(y, pred, c):
    sel = y == c
    return float((pred[sel] == c).mean()) if sel.any() else float("nan")


def h1_tests(models, n_boot=2000):
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(0)
    rows = []
    for a, b, question in PAIRS:
        if a not in models or b not in models:
            continue
        ra = {r["seed"]: r for r in models[a]["runs"]}
        rb = {r["seed"]: r for r in models[b]["runs"]}
        seeds = sorted(set(ra) & set(rb))
        ids_a, y, Pa = seed_avg_proba(models[a]["runs"])
        ids_b, yb, Pb = seed_avg_proba(models[b]["runs"])
        assert np.array_equal(ids_a, ids_b)
        pa, pb = Pa.argmax(1), Pb.argmax(1)
        for c in (0, 1):
            for metric in ("recall", "pr_auc"):
                row = {"A": a, "B": b, "question": question, "class": CLASSES[c], "metric": metric}
                va = [ra[s]["test"]["per_class"][c][metric] for s in seeds]
                vb = [rb[s]["test"]["per_class"][c][metric] for s in seeds]
                row.update(A_mean=round(np.mean(va), 4) if va else "", B_mean=round(np.mean(vb), 4) if vb else "")
                diffs = np.array(va) - np.array(vb)
                K = len(diffs)
                row["n_paired_seeds"] = K
                row["mean_diff"] = round(float(diffs.mean()), 4) if K else ""
                if K >= 2 and diffs.std(ddof=1) > 0:
                    s = diffs.std(ddof=1)
                    T = diffs.mean() * np.sqrt(K) / s
                    row.update(t_stat=round(float(T), 3), df=K - 1,
                               p_two_sided=round(float(2 * stats.t.sf(abs(T), K - 1)), 4))
                # paired bootstrap over test images on seed-averaged predictions
                boots = []
                for _ in range(n_boot):
                    i = rng.integers(0, len(y), len(y))
                    yy = y[i]
                    if metric == "recall":
                        boots.append(recall_of(yy, pa[i], c) - recall_of(yy, pb[i], c))
                    elif 0 < (yy == c).sum() < len(yy):
                        boots.append(average_precision_score(yy == c, Pa[i, c]) - average_precision_score(yy == c, Pb[i, c]))
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
                row.update(boot_ci95_low=round(float(lo), 4), boot_ci95_high=round(float(hi), 4),
                           ci_excludes_zero=bool(lo > 0 or hi < 0))
                rows.append(row)
    return rows


def fig_per_class_recall(models, out, keys):
    keys = [k for k in keys if k in models][:len(PALETTE)]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(11, 3.8))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        rec = np.array([[r["test"]["per_class"][c]["recall"] for c in range(10)] for r in models[k]["runs"]])
        err = rec.std(0, ddof=1) if len(rec) > 1 else None
        ax.bar(np.arange(10) + (j - (len(keys) - 1) / 2) * w, rec.mean(0), w * 0.92, yerr=err, capsize=1.5,
               color=PALETTE[j], label=k, error_kw={"lw": 0.6})
    import textwrap
    ax.set_xticks(np.arange(10), [f"{c}\n" + textwrap.fill(n, 12) for c, n in enumerate(CLASSES)], fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="Test recall", ylim=(0, 1), title="Per-class test recall (mean ± sd over seeds)")
    ax.axvspan(-0.5, 1.5, color="#efefef", zorder=-1)
    ax.legend(ncol=len(keys), fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Per-class test recall (mean ± sd over seeds); shaded = H1 classes")
    fig.savefig(out / "per_class_recall.png")
    plt.close(fig)


def fig_confusion(models, out, key):
    if key not in models:
        return
    cm = np.mean([np.array(r["test"]["confusion_matrix_row_normalized"]) for r in models[key]["runs"]], 0)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(10), range(10))
    ax.set_yticks(range(10), [f"{c} {n}" for c, n in enumerate(CLASSES)], fontsize=7)
    ax.set(xlabel="Predicted class", ylabel="True class", title=f"Row-normalized test confusion: {key}")
    ax.grid(False)
    fig.colorbar(im, fraction=0.046)
    fig.savefig(out / f"confusion_{key}.png")
    plt.close(fig)


def fig_svm_grid(results, out):
    p = results / "classical/svm/cv_results.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    Cs = sorted({float(r["C"]) for r in rows})
    gs = sorted({float(r["gamma"]) for r in rows})
    if len(Cs) < 2 or len(gs) < 2:
        return
    Z = np.full((len(gs), len(Cs)), np.nan)
    for r in rows:
        Z[gs.index(float(r["gamma"])), Cs.index(float(r["C"]))] = float(r["mean_cv_macro_f1"])
    fig, ax = plt.subplots(figsize=(4, 3.2))
    im = ax.imshow(Z, cmap="Blues", origin="lower")
    for i in range(len(gs)):
        for j in range(len(Cs)):
            ax.text(j, i, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if Z[i, j] > np.nanmean(Z) else "#191919")
    ax.set_xticks(range(len(Cs)), Cs)
    ax.set_yticks(range(len(gs)), gs)
    ax.set(xlabel="C (slack penalty)", ylabel="gamma (RBF width)", title="RBF SVM: 5-fold CV macro F1")
    ax.grid(False)
    fig.colorbar(im, fraction=0.046)
    fig.savefig(out / "svm_grid.png")
    plt.close(fig)


def fig_training_curves(models, out):
    keys = [k for k, m in models.items() if m["kind"] == "deep"][:len(PALETTE)]
    if not keys:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for j, k in enumerate(keys):
        h = list(csv.DictReader((models[k]["runs"][0]["dir"] / "history.csv").open()))
        e = [int(r["epoch"]) for r in h]
        axes[0].plot(e, [float(r["train_loss"]) for r in h], color=PALETTE[j], lw=2, label=k)
        axes[1].plot(e, [float(r["val_macro_f1"]) for r in h], color=PALETTE[j], lw=2, label=k)
    axes[0].set(xlabel="Epoch", ylabel="Training loss (weighted CE)", title="Training loss (first seed)")
    axes[1].set(xlabel="Epoch", ylabel="Validation macro F1", title="Validation macro F1 (first seed)")
    axes[1].legend(fontsize=7, frameon=False)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def occlusion(models, out):
    rows = []
    for k, m in models.items():
        for r in m["runs"]:
            p = r["dir"] / "occlusion_test.csv"
            if p.exists():
                rows += list(csv.DictReader(p.open()))
    if not rows:
        return
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], float(r["radius_fraction"]))].append(r)
    table = []
    for (k, rad), rs in sorted(agg.items()):
        table.append({"model": k, "radius_fraction": rad, "n_seeds": len(rs),
                      **{f: round(np.mean([float(x[f]) for x in rs]), 4)
                         for f in ("macro_f1", "recall_disturbed", "recall_merging")}})
    save_csv(out.parent / "occlusion_summary.csv", table)
    keys = sorted({t["model"] for t in table})[:len(PALETTE)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, f, title in zip(axes, ("recall_disturbed", "recall_merging"), ("Disturbed", "Merging")):
        for j, k in enumerate(keys):
            t = [x for x in table if x["model"] == k]
            ax.plot([x["radius_fraction"] for x in t], [x[f] for x in t], "-o", ms=4, lw=2, color=PALETTE[j], label=k)
        ax.set(xlabel="Kept central radius (fraction of half-width)", title=f"{title} recall under periphery occlusion")
        ax.invert_xaxis()
    axes[0].set_ylabel("Test recall")
    axes[1].legend(fontsize=7, frameon=False)
    fig.savefig(out / "occlusion.png")
    plt.close(fig)


def attention(models, out):
    rows = []
    for k, m in models.items():
        for r in m["runs"]:
            p = r["dir"] / "attention_distance_test.csv"
            if p.exists():
                rows += list(csv.DictReader(p.open()))
    if not rows:
        return
    agg = defaultdict(list)
    for r in rows:
        agg[(r["model"], int(r["layer"]), r["class"])].append(float(r["mean_distance_patches"]))
    table = [{"model": k, "layer": l, "class": c, "mean_distance_patches": round(float(np.mean(v)), 3)}
             for (k, l, c), v in sorted(agg.items())]
    save_csv(out.parent / "attention_distance_summary.csv", table)
    keys = sorted({t["model"] for t in table})[:len(PALETTE)]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for j, k in enumerate(keys):
        t = [x for x in table if x["model"] == k and x["class"] == "all"]
        ax.plot([x["layer"] for x in t], [x["mean_distance_patches"] for x in t], "-o", ms=4, lw=2, color=PALETTE[j], label=k)
    ax.set(xlabel="Layer", ylabel="Mean attention distance (patches)", title="How far each layer attends (test images)")
    ax.legend(fontsize=7, frameon=False)
    fig.savefig(out / "attention_distance.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    a = ap.parse_args()
    out = a.results / "summary"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    models = collect(a.results)
    if not models:
        raise SystemExit(f"no finished runs under {a.results}")
    table = main_table(models)
    save_csv(out / "main_table.csv", table)
    save_csv(out / "per_class_recall.csv", [
        {"model": k, **{CLASSES[c]: round(float(np.mean([r["test"]["per_class"][c]["recall"] for r in m["runs"]])), 4)
                        for c in range(10)}} for k, m in models.items()])
    save_csv(out / "h1_tests.csv", h1_tests(models))
    best_classical = next((r["model"] for r in table if r["kind"] == "classical"), None)
    fig_per_class_recall(models, figs, [best_classical, "cnn_scratch", "resnet50", "vit_s16", "convnext_t", "swin_t"])
    best = table[0]["model"]
    fig_confusion(models, figs, best)
    fig_svm_grid(a.results, figs)
    fig_training_curves(models, figs)
    occlusion(models, figs)
    attention(models, figs)
    print(f"{len(models)} models summarized -> {out}")
    for r in table:
        print(f"  {r['model']:<16} macroF1={r['macro_f1']:.4f}  recall D={r['recall_disturbed']:.3f} M={r['recall_merging']:.3f}")


if __name__ == "__main__":
    main()
