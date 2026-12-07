"""H1 ablation F: mean attention distance of ViT models.

For every layer and head we compute, for each patch query i, the attention-weighted distance
sum_j a_ij * ||p_i - p_j|| to the patch keys j (attention to the CLS token is excluded and the
weights are renormalised over patches), averaged over query patches. Distances are in patch units
(1 patch = 16 px of the 224 px input). Results are averaged per true class.

If global attention matters for Disturbed / Merging, a global ViT should (i) use long-range attention
in early layers, which the local-attention ablation cannot, and (ii) possibly attend farther on those
classes than on compact classes such as Round Smooth.

Output: <run_dir>/attention_distance_<split>.csv (model, seed, layer, class, mean distance over heads,
min / max head) and attention_distance_<split>.npz (images x layers x heads).

Usage:
  python attention_distance.py results/deep/vit_s16/seed0 results/deep/vit_s16_local3/seed0
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from galaxy_deep import GalaxyDataset, ensure_image_cache, load_run
from galaxy_eval import CLASSES, load_split_indices, save_csv


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--split", default="test", choices=["validation", "test"])
    ap.add_argument("--max-images", type=int, default=1000, help="random class-stratified subset size")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    cache, labels = ensure_image_cache(a.root)
    idx = load_split_indices(a.root)[a.split]
    rng = np.random.default_rng(0)
    if len(idx) > a.max_images:  # keep every class represented in proportion
        idx = np.sort(np.concatenate([rng.permutation(idx[labels[idx] == c])[:max(1, int(a.max_images * np.mean(labels[idx] == c)))]
                                      for c in range(10)]))
    loader = torch.utils.data.DataLoader(GalaxyDataset(cache, labels, idx, augment=False), batch_size=a.batch_size)

    for run in a.runs:
        model, pre, cfg = load_run(run, device)
        if not hasattr(model, "blocks") or not hasattr(model.blocks[0].attn, "record_attention"):
            print(f"skip {run}: not a ViT model")
            continue
        gh, gw = model.galaxy_grid
        P = model.galaxy_prefix
        ys, xs = np.divmod(np.arange(gh * gw), gw)
        dist = torch.tensor(np.hypot(ys[:, None] - ys[None], xs[:, None] - xs[None]), dtype=torch.float32, device=device)
        for blk in model.blocks:
            blk.attn.record_attention = True
        per_image, y_all = [], []
        for x, y, _ in loader:
            model(pre(x.to(device)))
            layers = []
            for blk in model.blocks:
                att = blk.attn.last_attention[:, :, P:, P:].float()        # (B, heads, patches, patches)
                att = att / att.sum(-1, keepdim=True).clamp_min(1e-12)
                layers.append((att * dist).sum(-1).mean(-1))               # (B, heads)
            per_image.append(torch.stack(layers, 1).cpu().numpy())        # (B, layers, heads)
            y_all.append(y.numpy())
        for blk in model.blocks:
            blk.attn.record_attention = False
        D, y = np.concatenate(per_image), np.concatenate(y_all)
        np.savez_compressed(Path(run) / f"attention_distance_{a.split}.npz", distance=D, y=y)
        rows = []
        for layer in range(D.shape[1]):
            for c in list(range(10)) + ["all"]:
                sel = np.ones(len(y), bool) if c == "all" else y == c
                if not sel.any():
                    continue
                heads = D[sel, layer].mean(0)
                rows.append({"model": cfg["model"], "seed": cfg["seed"], "layer": layer + 1,
                             "class": "all" if c == "all" else CLASSES[c], "n_images": int(sel.sum()),
                             "mean_distance_patches": float(heads.mean()),
                             "min_head": float(heads.min()), "max_head": float(heads.max())})
        save_csv(Path(run) / f"attention_distance_{a.split}.csv", rows)
        print(f"{cfg['model']}: layer-1 mean distance {D[:, 0].mean():.2f}, last layer {D[:, -1].mean():.2f} patches", flush=True)


if __name__ == "__main__":
    main()
