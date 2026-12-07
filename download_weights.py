"""Download and cache every pretrained checkpoint used by train_deep.py (run on a machine with internet,
e.g. the Kamiak login node). Training jobs can then run with HF_HUB_OFFLINE=1."""
import timm
from galaxy_deep import MODEL_ZOO

for key, spec in MODEL_ZOO.items():
    if spec["timm"]:
        timm.create_model(spec["timm"], pretrained=True, num_classes=10)
        print("cached", key, spec["timm"])
