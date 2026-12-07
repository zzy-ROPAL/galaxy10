"""Train / fine-tune one deep model on the frozen data_v1 split and evaluate it.

Recipe (identical for every pretrained model, so differences come from the architecture):
  * input 256x256 -> resized to 224x224 on the GPU; ImageNet normalization for pretrained models,
    training-set channel statistics for the scratch CNN
  * augmentation (training only): random 90-degree rotation + horizontal flip (dihedral group D4)
  * class-weighted cross-entropy, w_c = n / (10 n_c)  (imbalance 7.93:1)
  * AdamW, linear warm-up (1 epoch) then cosine decay, weight decay 0.05
  * mixed precision on GPU; early stopping on validation macro F1 (patience 5)
  * the checkpoint with the best validation macro F1 is evaluated once on validation and test

Outputs under results/deep/<model>/seed<seed>/ :
  run.json            configuration, parameter count, timings, best epoch, environment
  history.csv         per-epoch train loss / acc, val loss / macro F1 / recall(Disturbed, Merging), lr
  checkpoint.pt       best weights (state_dict)
  validation_* / test_*  metrics JSON, per-class CSV, per-image probabilities (npz)

Examples:
  python train_deep.py --model vit_s16 --seed 0
  python train_deep.py --model cnn_scratch --seed 0 --lr 1e-3 --epochs 40
  python train_deep.py --model resnet50 --seed 0 --lr 3e-4 --tag lr3e-4   # LR sweep run
"""
import argparse
import csv
import json
import platform
import random
import time
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from galaxy_deep import (GalaxyDataset, GpuPreprocess, MODEL_ZOO, build_model, channel_stats,
                         cosine_with_warmup, count_parameters, ensure_image_cache)
from galaxy_eval import (balanced_class_weights, compute_metrics, load_split_indices, save_json,
                         write_run_outputs)

DEFAULTS = {  # per-model defaults; any of them can be overridden from the command line
    "cnn_scratch": {"lr": 1e-3, "epochs": 40, "batch_size": 64},
    "_pretrained": {"lr": 1e-4, "epochs": 20, "batch_size": 64},
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def env_versions():
    out = {"python": platform.python_version(), "torch": torch.__version__,
           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    for p in ["timm", "numpy", "scikit-learn"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


@torch.no_grad()
def predict(model, pre, loader, device, amp_dtype, max_batches=None):
    model.eval()
    probs, ys, ids, losses = [], [], [], []
    for b, (x, y, idx) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(pre(x))
        logits = logits.float()
        losses.append(nn.functional.cross_entropy(logits, y, reduction="sum").item())
        probs.append(logits.softmax(1).cpu().numpy())
        ys.append(y.cpu().numpy())
        ids.append(idx.numpy())
    y = np.concatenate(ys)
    return np.concatenate(probs), y, np.concatenate(ids), sum(losses) / max(1, len(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_ZOO))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--h5", type=Path, default=None, help="default: <root>/data/raw/Galaxy10_DECals_NoDuplicated.h5")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/results/deep")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. an LR-sweep label")
    ap.add_argument("--timm-name", default=None, help="override the timm checkpoint name")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--no-class-weights", action="store_true", help="imbalance ablation")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-batches", type=int, default=None, help="smoke-test only: limit batches per epoch")
    a = ap.parse_args()

    root = a.root.resolve()
    d = DEFAULTS["cnn_scratch" if a.model == "cnn_scratch" else "_pretrained"]
    lr = a.lr or d["lr"]
    epochs = a.epochs or d["epochs"]
    bs = a.batch_size or d["batch_size"]
    run_dir = (a.out or root / "results/deep").resolve() / (a.model + (f"_{a.tag}" if a.tag else "")) / f"seed{a.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = torch.device(a.device)
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.backends.cudnn.benchmark = True

    cache, labels = ensure_image_cache(root, a.h5)
    split = load_split_indices(root)
    model, mean, std, spec = build_model(a.model, pretrained=not a.no_pretrained, timm_name=a.timm_name)
    if mean is None:  # scratch CNN: training-set statistics only (no held-out leakage)
        mean, std = channel_stats(cache, split["train"])
    model.to(device)
    pre = GpuPreprocess(a.img_size, mean, std).to(device)
    total_params, trainable_params = count_parameters(model)

    g = torch.Generator().manual_seed(a.seed)
    mk = lambda s, aug, shuffle: torch.utils.data.DataLoader(
        GalaxyDataset(cache, labels, split[s], aug), batch_size=bs, shuffle=shuffle, generator=g if shuffle else None,
        num_workers=a.workers, pin_memory=device.type == "cuda", drop_last=False,
        persistent_workers=a.workers > 0)
    train_loader, val_loader, test_loader = mk("train", True, True), mk("validation", False, False), mk("test", False, False)

    y_train = labels[split["train"]]
    weights = None if a.no_class_weights else torch.tensor(balanced_class_weights(y_train), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=a.label_smoothing)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps_per_epoch = min(len(train_loader), a.max_batches or len(train_loader))
    sched = cosine_with_warmup(opt, int(a.warmup_epochs * steps_per_epoch), epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    config = {"model": a.model, "seed": a.seed, "tag": a.tag, "timm_name": spec.get("timm_resolved"),
              "family": spec["family"], "attention": spec["attention"], "pretrained": not a.no_pretrained,
              "lr": lr, "epochs_max": epochs, "batch_size": bs, "weight_decay": a.weight_decay,
              "warmup_epochs": a.warmup_epochs, "patience": a.patience, "img_size": a.img_size,
              "label_smoothing": a.label_smoothing, "class_weighted": not a.no_class_weights,
              "augmentation": "D4: random rot90 + horizontal flip", "optimizer": "AdamW", "schedule": "warmup+cosine",
              "amp": str(amp_dtype), "norm_mean": list(mean), "norm_std": list(std),
              "params_total": total_params, "params_trainable": trainable_params,
              "data_split": "metadata/data_v1 (seed 42)", "environment": env_versions()}
    save_json(run_dir / "run.json", config)
    print(json.dumps({k: config[k] for k in ["model", "timm_name", "seed", "lr", "epochs_max", "params_total"]}), flush=True)

    history, best_f1, best_epoch, bad = [], -1.0, -1, 0
    t_start = time.time()
    for epoch in range(epochs):
        model.train()
        t0, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for b, (x, y, _) in enumerate(train_loader):
            if a.max_batches and b >= a.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(pre(x))
                loss = criterion(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        proba, yv, _, val_loss = predict(model, pre, val_loader, device, amp_dtype, a.max_batches)
        m = compute_metrics(yv, proba)
        row = {"epoch": epoch + 1, "train_loss": loss_sum / max(1, seen), "train_acc": correct / max(1, seen),
               "val_loss": val_loss, "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
               "val_recall_disturbed": m["per_class"][0]["recall"], "val_recall_merging": m["per_class"][1]["recall"],
               "lr": opt.param_groups[0]["lr"], "epoch_seconds": time.time() - t0}
        history.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = m["macro_f1"], epoch + 1, 0
            torch.save(model.state_dict(), run_dir / "checkpoint.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop at epoch {epoch + 1} (best {best_epoch})", flush=True)
                break
    train_seconds = time.time() - t_start
    with (run_dir / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True))
    results = {}
    for s, loader in (("validation", val_loader), ("test", test_loader)):
        t0 = time.time()
        proba, y, ids, _ = predict(model, pre, loader, device, amp_dtype, a.max_batches)
        results[s] = write_run_outputs(run_dir, s, ids, y, proba)
        results[s]["inference_seconds"] = time.time() - t0
    config.update(best_epoch=best_epoch, epochs_run=len(history), best_val_macro_f1=best_f1,
                  train_seconds=train_seconds, test_macro_f1=results["test"]["macro_f1"],
                  test_accuracy=results["test"]["accuracy"],
                  test_recall_disturbed=results["test"]["per_class"][0]["recall"],
                  test_recall_merging=results["test"]["per_class"][1]["recall"],
                  test_inference_seconds=results["test"]["inference_seconds"])
    save_json(run_dir / "run.json", config)
    print(f"done: best epoch {best_epoch}, val macroF1 {best_f1:.4f}, test macroF1 {results['test']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
