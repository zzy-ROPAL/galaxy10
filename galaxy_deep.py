"""Shared deep-learning components: image cache, dataset, augmentation, model zoo,
and the local-attention mask used for the H1 ablation.

Model zoo (all pretrained weights are ImageNet-1k only, so pretraining data is matched):

  key             timm checkpoint                          params  role
  cnn_scratch     (custom 5-block CNN)                      ~2.4M  scratch baseline
  resnet50        resnet50.a1_in1k                          23.5M  CNN   (pair with vit_s16)
  vit_s16         deit_small_patch16_224.fb_in1k            21.7M  global attention (CLS token)
  convnext_t      convnext_tiny.fb_in1k                     27.8M  CNN   (pair with swin_t)
  swin_t          swin_tiny_patch4_window7_224.ms_in1k      27.5M  LOCAL windowed attention
  vit_s16_avg     deit_small, mean-pooled, global attention 21.7M  H1 ablation: control
  vit_s16_local3  deit_small, mean-pooled, 3x3 patch window 21.7M  H1 ablation: local attention
  resnet18        resnet18.a1_in1k                          11.2M  size-scaling control
  vit_ti16        deit_tiny_patch16_224.fb_in1k              5.5M  size-scaling control

The ablation pair vit_s16_avg / vit_s16_local3 has identical weights, parameters, pooling and
training recipe; the ONLY difference is whether each patch token may attend to all 196 patches
(global) or only to its 3x3 patch neighbourhood (local). The CLS token is isolated in both so that
it cannot act as a global shortcut, and the classifier reads the mean of the patch tokens.
"""
import json
import math
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
H5_NAME = "Galaxy10_DECals_NoDuplicated.h5"

MODEL_ZOO = {
    "cnn_scratch":    {"timm": None, "family": "scratch CNN", "attention": "none"},
    "resnet50":       {"timm": "resnet50.a1_in1k", "family": "CNN", "attention": "none"},
    "vit_s16":        {"timm": "deit_small_patch16_224.fb_in1k", "family": "Transformer", "attention": "global"},
    "convnext_t":     {"timm": "convnext_tiny.fb_in1k", "family": "CNN", "attention": "none"},
    "swin_t":         {"timm": "swin_tiny_patch4_window7_224.ms_in1k", "family": "Transformer", "attention": "local window 7x7"},
    "vit_s16_avg":    {"timm": "deit_small_patch16_224.fb_in1k", "family": "Transformer (ablation)", "attention": "global",
                       "global_pool": "avg", "window": 0},
    "vit_s16_local3": {"timm": "deit_small_patch16_224.fb_in1k", "family": "Transformer (ablation)", "attention": "local 3x3 patches",
                       "global_pool": "avg", "window": 3},
    "resnet18":       {"timm": "resnet18.a1_in1k", "family": "CNN (scaling)", "attention": "none"},
    "vit_ti16":       {"timm": "deit_tiny_patch16_224.fb_in1k", "family": "Transformer (scaling)", "attention": "global"},
}


# ----------------------------------------------------------------------------- data
def image_cache_path(root):
    return Path(root) / "data/processed/images_v1_uint8.npy"


def ensure_image_cache(root, h5_path=None, chunk=512):
    """Copy the HDF5 images once into an uncompressed .npy memmap (fast random access for
    multi-worker loading). Row i of the cache is original HDF5 row i. Returns (cache_path, labels)."""
    import h5py
    root = Path(root)
    h5_path = Path(h5_path) if h5_path else root / "data/raw" / H5_NAME
    cache = image_cache_path(root)
    labels_path = cache.with_name("labels_v1.npy")
    with h5py.File(h5_path, "r") as f:
        n = f["images"].shape[0]
        if not (cache.exists() and labels_path.exists()):
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.npy")
            out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=f["images"].shape)
            for s in range(0, n, chunk):
                out[s:s + chunk] = f["images"][s:s + chunk]
                print(f"image cache: {min(s + chunk, n)}/{n}", flush=True)
            out.flush()
            del out
            tmp.replace(cache)
            np.save(labels_path, f["ans"][:].astype(np.int64))
    return cache, np.load(labels_path)


class GalaxyDataset(torch.utils.data.Dataset):
    """Returns (uint8 tensor 3x256x256, label, original index). Training augmentation is the
    dihedral group D4 (random 90-degree rotation + horizontal flip): galaxy class does not
    depend on orientation, and these transforms create no interpolation artifacts."""

    def __init__(self, cache_path, labels, indices, augment):
        self.cache_path, self.labels = str(cache_path), labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self._mm = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._mm is None:  # opened lazily in each worker process
            self._mm = np.load(self.cache_path, mmap_mode="r")
        idx = int(self.indices[i])
        img = torch.from_numpy(np.array(self._mm[idx])).permute(2, 0, 1)
        if self.augment:
            k = int(torch.randint(4, ()).item())
            if k:
                img = torch.rot90(img, k, dims=(1, 2))
            if torch.rand(()) < 0.5:
                img = torch.flip(img, dims=(2,))
            img = img.contiguous()
        return img, int(self.labels[idx]), idx


class GpuPreprocess(nn.Module):
    """uint8 batch -> float, resize to the model resolution, normalize. Runs on the GPU."""

    def __init__(self, size, mean, std):
        super().__init__()
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float() / 255.0
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        return (x - self.mean) / self.std


def channel_stats(cache_path, indices, max_images=2000, seed=0):
    """Training-set channel mean/std for the scratch CNN (pretrained models use ImageNet stats)."""
    mm = np.load(cache_path, mmap_mode="r")
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(indices, size=min(max_images, len(indices)), replace=False))
    x = np.stack([mm[i] for i in pick]).astype(np.float64) / 255.0
    return tuple(x.mean((0, 1, 2)).tolist()), tuple(x.std((0, 1, 2)).tolist())


# ----------------------------------------------------------------------------- models
class ScratchCNN(nn.Module):
    """Five blocks of [conv3x3-BN-ReLU] x2 + 2x2 max-pool, global average pooling, dropout, linear."""

    def __init__(self, n_classes=10, widths=(32, 64, 128, 256, 256), dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers += [nn.Conv2d(c_in, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def local_attention_mask(grid, window, n_prefix):
    """Boolean (N, N) mask, True = may attend. Patch tokens attend to patches within a
    window x window neighbourhood (Chebyshev radius window//2). window=0 means global.
    Prefix (CLS) tokens attend only to themselves and are not attended to (isolated)."""
    gh, gw = grid
    n = n_prefix + gh * gw
    ys, xs = np.divmod(np.arange(gh * gw), gw)
    if window and window > 0:
        r = window // 2
        allowed = (np.abs(ys[:, None] - ys[None]) <= r) & (np.abs(xs[:, None] - xs[None]) <= r)
    else:
        allowed = np.ones((gh * gw, gh * gw), dtype=bool)
    mask = np.zeros((n, n), dtype=bool)
    mask[n_prefix:, n_prefix:] = allowed
    mask[np.arange(n_prefix), np.arange(n_prefix)] = True
    return torch.from_numpy(mask)


def _masked_attention_forward(self, x, attn_mask=None, is_causal=False):
    """Replacement forward for timm ViT Attention: applies the stored token mask and can
    record the attention probabilities (for attention-distance analysis)."""
    B, N, C = x.shape
    gate = self.gate(x).sigmoid() if getattr(self, "gate", None) is not None else None
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    mask = self.galaxy_mask.to(x.device) if self.galaxy_mask is not None else None
    if self.record_attention:
        attn = (q * self.scale) @ k.transpose(-2, -1)
        if mask is not None:
            attn = attn.masked_fill(~mask, float("-inf"))
        attn = attn.softmax(-1)
        self.last_attention = attn.detach()
        out = attn @ v
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.attn_drop.p if self.training else 0.0)
    out = out.transpose(1, 2).reshape(B, N, -1)
    if getattr(self, "norm", None) is not None:
        out = self.norm(out)
    if gate is not None:
        out = out * gate
    return self.proj_drop(self.proj(out))


def patch_vit_attention(model, window=None):
    """Patch every attention block of a timm ViT. window=None: standard unmasked attention
    (recording still possible). window=0: global patch attention with the CLS token isolated.
    window=k>0: local k x k patch attention with the CLS token isolated."""
    grid = tuple(model.patch_embed.grid_size)
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    mask = None if window is None else local_attention_mask(grid, window, n_prefix)
    for blk in model.blocks:
        a = blk.attn
        a.galaxy_mask = mask
        a.record_attention = False
        a.last_attention = None
        a.forward = types.MethodType(_masked_attention_forward, a)
    model.galaxy_grid, model.galaxy_prefix = grid, n_prefix
    return model


def build_model(key, pretrained=True, n_classes=10, timm_name=None):
    """Return (model, normalization mean, std, metadata dict)."""
    spec = dict(MODEL_ZOO[key])
    if key == "cnn_scratch":
        return ScratchCNN(n_classes), None, None, spec
    import timm
    name = timm_name or spec["timm"]
    kwargs = {"num_classes": n_classes}
    if "global_pool" in spec:
        kwargs["global_pool"] = spec["global_pool"]
    model = timm.create_model(name, pretrained=pretrained, **kwargs)
    if "window" in spec or key in ("vit_s16", "vit_ti16"):
        patch_vit_attention(model, spec.get("window"))
    cfg = model.pretrained_cfg or {}
    mean = tuple(cfg.get("mean", IMAGENET_MEAN))
    std = tuple(cfg.get("std", IMAGENET_STD))
    spec["timm_resolved"] = name
    return model, mean, std, spec


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def load_run(run_dir, device="cpu"):
    """Rebuild a trained model from a results/deep/<model>/seed<k>/ directory."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "run.json").read_text())
    model, _, _, _ = build_model(cfg["model"], pretrained=False, timm_name=cfg.get("timm_name"))
    state = torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    pre = GpuPreprocess(cfg["img_size"], cfg["norm_mean"], cfg["norm_std"]).to(device)
    return model, pre, cfg


def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)
