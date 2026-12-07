"""H1 ablation E: periphery occlusion test.

Hypothesis H1 says global attention helps Disturbed / Merging because their evidence (tidal tails,
companions, asymmetric outskirts) lies far from the galaxy centre. If so, hiding the periphery should
hurt those classes MORE for the global-attention model than for CNNs / local-attention models.

For each trained run we keep a central disc of radius r * 128 px (in the 256 x 256 image) and replace
everything outside with that image's own background level (per-channel median of the outer ring),
then re-evaluate. r = 1.0 is the unoccluded baseline (the full square image is kept).

Output: <run_dir>/occlusion_<split>.csv with one row per radius: macro F1, accuracy and, for every class,
recall and PR-AUC. Use summarize_results.py to compare models.

Usage:
  python eval_occlusion.py results/deep/vit_s16/seed0 results/deep/resnet50/seed0 --split test
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from galaxy_deep import GalaxyDataset, ensure_image_cache, load_run
from galaxy_eval import CLASSES, compute_metrics, load_split_indices, save_csv

RADII = (1.0, 0.75, 0.6, 0.45, 0.3)


def occlude(x, r):
    """x: uint8 batch (B,3,256,256). Keep the central disc of radius r*H/2; fill outside with the
    per-image, per-channel median of the outer ring (r > 0.9)."""
    if r >= 1.0:
        return x
    B, C, H, W = x.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing="ij")
    rad = torch.hypot(yy - (H - 1) / 2, xx - (W - 1) / 2) / (H / 2)
    ring = rad > 0.9
    bg = x[:, :, ring].float().median(dim=2).values.round().to(x.dtype)  # (B, C)
    keep = (rad <= r).view(1, 1, H, W)
    return torch.where(keep, x, bg.view(B, C, 1, 1))


@torch.no_grad()
def evaluate(model, pre, loader, device, r):
    probs, ys = [], []
    for x, y, _ in loader:
        x = occlude(x.to(device), r)
        probs.append(model(pre(x)).float().softmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--radii", type=float, nargs="+", default=list(RADII))
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    cache, labels = ensure_image_cache(a.root)
    idx = load_split_indices(a.root)[a.split]
    loader = torch.utils.data.DataLoader(GalaxyDataset(cache, labels, idx, augment=False),
                                         batch_size=a.batch_size, num_workers=a.workers)
    for run in a.runs:
        model, pre, cfg = load_run(run, device)
        rows = []
        for r in a.radii:
            proba, y = evaluate(model, pre, loader, device, r)
            m = compute_metrics(y, proba)
            row = {"model": cfg["model"], "seed": cfg["seed"], "radius_fraction": r,
                   "macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}
            for c in m["per_class"]:
                key = CLASSES[c["class_id"]].lower().replace(" ", "_").replace("-", "_")
                row[f"recall_{key}"] = c["recall"]
                row[f"pr_auc_{key}"] = c["pr_auc"]
            rows.append(row)
            print(f"{cfg['model']} seed{cfg['seed']} r={r}: macroF1={m['macro_f1']:.4f} "
                  f"recall D={row['recall_disturbed']:.3f} M={row['recall_merging']:.3f}", flush=True)
        save_csv(Path(run) / f"occlusion_{a.split}.csv", rows)


if __name__ == "__main__":
    main()
