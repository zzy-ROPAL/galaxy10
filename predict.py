"""Demo: classify galaxy images with a trained model.

Two ways to use it:

  # 1. Random test-set images from the Galaxy10 DECaLS HDF5 file (shows true vs predicted class)
  python predict.py --run results/deep/convnext_t/seed0 --n 8

  # 2. Your own image file(s) (any size; colour JPG/PNG cutout centred on a galaxy)
  python predict.py --run results/deep/convnext_t/seed0 --image my_galaxy.png other.jpg

Requirements: the run directory must contain run.json (committed to the repository) and
checkpoint.pt (the trained weights; NOT on GitHub because of its size - it is written by
train_deep.py, so it exists on the machine that ran the experiments). Installing
requirements-models.txt is enough; no GPU is needed for a few images.

Output: the top-3 classes with probabilities are printed for each image, and a figure
is saved to results/demo/predictions_<model>.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from galaxy_deep import H5_NAME, load_run
from galaxy_eval import CLASSES, load_split_indices

ROOT = Path(__file__).resolve().parent


def load_test_images(h5_path, n, seed):
    """n random images from the frozen test split, read directly from the raw HDF5 file."""
    import h5py
    test = load_split_indices(ROOT)["test"]
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(test, size=n, replace=False))
    with h5py.File(h5_path, "r") as f:
        imgs = np.stack([f["images"][int(i)] for i in pick])
        labels = np.array([int(f["ans"][int(i)]) for i in pick])
    names = [f"test row {i}" for i in pick]
    return imgs, labels, names


def load_image_files(paths):
    """Read image files, convert to RGB and resize to the 256 x 256 Galaxy10 format."""
    from PIL import Image
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((256, 256), Image.BICUBIC)
        imgs.append(np.asarray(im, dtype=np.uint8))
    return np.stack(imgs), None, [Path(p).name for p in paths]


@torch.no_grad()
def predict(model, pre, imgs, device):
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).contiguous().to(device)  # uint8 (B,3,256,256)
    return torch.softmax(model(pre(x)).float(), dim=1).cpu().numpy()


def save_figure(imgs, proba, labels, names, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(imgs)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.6 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k in range(n):
        ax = axes.ravel()[k]
        ax.imshow(imgs[k])
        p = int(proba[k].argmax())
        text = f"pred: {CLASSES[p]} ({proba[k, p]:.2f})"
        color = "black"
        if labels is not None:
            text += f"\ntrue: {CLASSES[labels[k]]}"
            color = "tab:green" if p == labels[k] else "tab:red"
        ax.set_title(text, fontsize=8.5, color=color)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/deep/convnext_t/seed0",
                    help="trained run directory containing run.json and checkpoint.pt")
    ap.add_argument("--image", nargs="+", help="image file(s) to classify instead of test-set images")
    ap.add_argument("--n", type=int, default=8, help="number of random test images (default 8)")
    ap.add_argument("--seed", type=int, default=0, help="seed for picking test images")
    ap.add_argument("--h5", default=str(ROOT / "data/raw" / H5_NAME), help="path to the Galaxy10 HDF5 file")
    ap.add_argument("--out", default=None, help="output figure path")
    a = ap.parse_args(argv)

    run = Path(a.run)
    if not (run / "checkpoint.pt").exists():
        sys.exit(f"{run / 'checkpoint.pt'} not found. Model weights are not stored on GitHub; "
                 "train the model with train_deep.py (see docs/TRAINING.md) or copy checkpoint.pt "
                 "from the machine that ran the experiments.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pre, cfg = load_run(run, device)

    if a.image:
        imgs, labels, names = load_image_files(a.image)
    else:
        if not Path(a.h5).exists():
            sys.exit(f"{a.h5} not found. Download {H5_NAME} from https://zenodo.org/records/10845026 "
                     "into data/raw/, or use --image to classify your own files.")
        imgs, labels, names = load_test_images(a.h5, a.n, a.seed)

    proba = predict(model, pre, imgs, device)
    print(f"model: {cfg['model']} (seed {cfg['seed']}, test macro F1 {cfg.get('test_macro_f1', float('nan')):.3f})")
    for k, name in enumerate(names):
        top = np.argsort(proba[k])[::-1][:3]
        line = ", ".join(f"{CLASSES[c]} {proba[k, c]:.2f}" for c in top)
        truth = f" | true: {CLASSES[labels[k]]}" if labels is not None else ""
        print(f"{name:>16}: {line}{truth}")
    if labels is not None:
        print(f"correct: {(proba.argmax(1) == labels).sum()}/{len(labels)}")

    out = Path(a.out) if a.out else ROOT / "results/demo" / f"predictions_{cfg['model']}.png"
    save_figure(imgs, proba, labels, names, out, f"{cfg['model']} predictions")
    print(f"figure saved to {out}")


if __name__ == "__main__":
    main()
