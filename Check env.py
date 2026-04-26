"""
check_env.py
============
Run this BEFORE training to verify your environment is set up correctly.
Checks Python, PyTorch, CUDA, Detectron2, your dataset files, and GPU lock.

Usage:
    conda activate inf117_dental
    CUDA_VISIBLE_DEVICES=1 python check_env.py
"""

import os
import sys
import json

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ANN_DIR     = os.path.join(DATASET_DIR, "annotations")
IMG_DIR     = os.path.join(DATASET_DIR, "images")

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"

errors   = []
warnings = []


def check(label, condition, error_msg=None, warn_msg=None):
    if condition:
        print(f"{PASS} {label}")
    elif warn_msg:
        print(f"{WARN} {label} — {warn_msg}")
        warnings.append(label)
    else:
        msg = error_msg or label
        print(f"{FAIL} {label} — {msg}")
        errors.append(label)


print("=" * 60)
print("INF-117 Environment Check")
print("=" * 60)

# ── Python ────────────────────────────────────────────────────────────────────
print("\n[ Python ]")
v = sys.version_info
check(
    f"Python version {v.major}.{v.minor}.{v.micro}",
    v >= (3, 10),
    error_msg="Python 3.10+ required"
)

# ── PyTorch ───────────────────────────────────────────────────────────────────
print("\n[ PyTorch ]")
try:
    import torch
    check(f"PyTorch installed ({torch.__version__})", True)
    check(
        "CUDA available",
        torch.cuda.is_available(),
        error_msg="No CUDA GPU found. Check nvidia-smi and CUDA_VISIBLE_DEVICES=1"
    )
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
        check(f"GPU visible: {gpu_name} ({gpu_mem:.1f} GB)", True)
        check(
            "CUDA_VISIBLE_DEVICES set to 1",
            os.environ.get("CUDA_VISIBLE_DEVICES") == "1",
            warn_msg="CUDA_VISIBLE_DEVICES not set to 1 — you may use the wrong GPU"
        )
        check(
            "GPU has enough memory (>= 16 GB recommended for A100)",
            gpu_mem >= 16,
            warn_msg=f"Only {gpu_mem:.1f} GB detected — reduce IMS_PER_BATCH if OOM errors occur"
        )
        check(
            "Mixed precision (AMP) supported",
            torch.cuda.get_device_capability(0)[0] >= 7,
            warn_msg="AMP not supported on this GPU — training will be slower"
        )
except ImportError:
    check("PyTorch installed", False, error_msg="pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")

# ── Detectron2 ────────────────────────────────────────────────────────────────
print("\n[ Detectron2 ]")
try:
    import detectron2
    check(f"Detectron2 installed ({detectron2.__version__})", True)
except ImportError:
    check("Detectron2 installed", False,
          error_msg="pip install 'git+https://github.com/facebookresearch/detectron2.git'")

try:
    import pycocotools
    check("pycocotools installed", True)
except ImportError:
    check("pycocotools installed", False, error_msg="pip install pycocotools")

try:
    import cv2
    check(f"opencv-python installed ({cv2.__version__})", True)
except ImportError:
    check("opencv-python installed", False, error_msg="pip install opencv-python")

# ── Dataset files ─────────────────────────────────────────────────────────────
print("\n[ Dataset ]")

for split, expected_imgs, expected_anns in [
    ("train", 327, 3336),
    ("val",   109, 1093),
    ("test",  110, 1122),
]:
    json_path = os.path.join(ANN_DIR, f"{split}.json")
    img_path  = os.path.join(IMG_DIR, split)

    check(
        f"annotations/{split}.json exists",
        os.path.exists(json_path),
        error_msg=f"Run convert_to_coco.py first"
    )

    if os.path.exists(json_path):
        with open(json_path) as f:
            data = json.load(f)

        n_imgs = len(data["images"])
        n_anns = len(data["annotations"])
        n_cats = len(data["categories"])

        check(
            f"{split}.json: {n_imgs} images, {n_anns} annotations, {n_cats} categories",
            n_imgs == expected_imgs and n_cats == 11,
            warn_msg=f"Expected {expected_imgs} images and 11 categories"
        )

        # check image files exist on disk
        img_dir = os.path.join(IMG_DIR, split)
        if os.path.isdir(img_dir):
            actual_on_disk = len([
                f for f in os.listdir(img_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])
            check(
                f"images/{split}/ has {actual_on_disk} image files on disk",
                actual_on_disk == n_imgs,
                warn_msg=f"JSON has {n_imgs} entries but {actual_on_disk} files on disk"
            )
        else:
            check(
                f"images/{split}/ directory exists",
                False,
                error_msg=f"Directory not found: {img_dir}"
            )

        # validate annotation structure
        ann_errors = []
        for ann in data["annotations"]:
            if "bbox" not in ann or len(ann["bbox"]) != 4:
                ann_errors.append(f"ann {ann['id']}: bad bbox")
            if "segmentation" not in ann or not ann["segmentation"]:
                ann_errors.append(f"ann {ann['id']}: missing segmentation")
            if ann.get("area", 0) <= 0:
                ann_errors.append(f"ann {ann['id']}: zero area")

        check(
            f"{split}.json: all annotations valid",
            len(ann_errors) == 0,
            error_msg=f"{len(ann_errors)} annotation errors found"
        )

# ── Project files ─────────────────────────────────────────────────────────────
print("\n[ Project scripts ]")
for script in ["Train.py", "validate.py", "Test.py", "Predict.py", "Check env.py"]:
    path = os.path.join(BASE_DIR, script)
    check(f"{script} exists", os.path.exists(path))

check(
    "data.yaml exists",
    os.path.exists(os.path.join(BASE_DIR, "data.yaml"))
)

# ── Output directories ────────────────────────────────────────────────────────
print("\n[ Output directories ]")
for d in ["output", "logs"]:
    path = os.path.join(BASE_DIR, d)
    os.makedirs(path, exist_ok=True)
    check(f"{d}/ directory ready", os.path.isdir(path))

# check if a trained model already exists
model_path = os.path.join(BASE_DIR, "output", "model_final.pth")
if os.path.exists(model_path):
    size_mb = os.path.getsize(model_path) / 1e6
    check(f"Trained model found (model_final.pth, {size_mb:.0f} MB)", True)
else:
    print(f"  [INFO] No trained model yet — run python train.py to start training")

# ── Summary ───────────────────────────────────────────────────────────────────
print("")
print("=" * 60)
if not errors and not warnings:
    print("All checks passed. You are ready to train.")
    print("")
    print("Next step:")
    print("  CUDA_VISIBLE_DEVICES=1 nohup python train.py > logs/train.log 2>&1 &")
elif not errors:
    print(f"Ready to train with {len(warnings)} warning(s) — see above.")
    print("")
    print("Next step:")
    print("  CUDA_VISIBLE_DEVICES=1 nohup python train.py > logs/train.log 2>&1 &")
else:
    print(f"NOT READY — {len(errors)} error(s) must be fixed before training.")
    print("")
    print("Errors:")
    for e in errors:
        print(f"  - {e}")
print("=" * 60)