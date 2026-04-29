"""
train.py
========
Mask R-CNN training script for the INF-117 dental endodontic segmentation project.

Dataset:  327 train images | 109 val images | 11 classes
Model:    Mask R-CNN R-50-FPN-3x (COCO pretrained)
Hardware: NVIDIA A100 GPU (GPU index 1 on shared server)

Usage:
    conda activate inf117_dental
    CUDA_VISIBLE_DEVICES=1 python train.py
    
    # or as a background job (recommended on shared server):
    CUDA_VISIBLE_DEVICES=1 nohup python train.py > logs/train.log 2>&1 &
"""

import os
import sys
import logging

# ── GPU LOCK ──────────────────────────────────────────────────────────────────
# Lock to GPU 1 on the shared server. This line must come before any torch import.
# GPU 1 will appear as cuda:0 inside this process.
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ANN_DIR     = os.path.join(DATASET_DIR, "annotations")
IMG_DIR     = os.path.join(DATASET_DIR, "images")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
LOG_DIR     = os.path.join(BASE_DIR, "logs")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ── CLASSES (must match data.yaml order exactly) ──────────────────────────────
CLASS_NAMES = [
    "Apical Lesion",    # 0
    "Main Root",        # 1
    "Main Canal",       # 2
    "Mesial Root",      # 3
    "Mesial Canal",     # 4
    "Distal Root",      # 5
    "Distal Canal",     # 6
    "Palatal Canal",    # 7  — only 26 instances, rare
    "Palatal Root",     # 8
    "Root Canal Filling",# 9
    "decay",            # 10
]
NUM_CLASSES = len(CLASS_NAMES)  # 11


def setup_logging():
    """Configure logging to both console and file."""
    log_path = os.path.join(LOG_DIR, "train.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def verify_gpu():
    """Confirm GPU is visible and log its name."""
    logger = logging.getLogger(__name__)
    if not torch.cuda.is_available():
        logger.error("No GPU found. Check CUDA_VISIBLE_DEVICES and driver.")
        sys.exit(1)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem  = torch.cuda.get_device_properties(0).total_memory / 1e9
    logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    logger.info(f"PyTorch: {torch.__version__}")
    logger.info(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES')}")


def register_datasets():
    """Register train and val COCO datasets with Detectron2."""
    # Only register if not already registered (safe to call multiple times)
    from detectron2.data import DatasetCatalog
    registered = list(DatasetCatalog)

    if "dental_train" not in registered:
        register_coco_instances(
            "dental_train",
            {},
            os.path.join(ANN_DIR, "train.json"),
            os.path.join(IMG_DIR, "train"),
        )
    if "dental_val" not in registered:
        register_coco_instances(
            "dental_val",
            {},
            os.path.join(ANN_DIR, "val.json"),
            os.path.join(IMG_DIR, "val"),
        )


def build_config():
    """Build and return the Detectron2 config for this dental dataset."""
    cfg = get_cfg()

    # Mask R-CNN with ResNet-50 + FPN backbone — best balance for 327 training images
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))

    # COCO pretrained weights — essential for small medical datasets
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )

    cfg.DATASETS.TRAIN = ("dental_train",)
    cfg.DATASETS.TEST  = ("dental_val",)

    # ── Model ────────────────────────────────────────────────────────────────
    cfg.MODEL.ROI_HEADS.NUM_CLASSES          = NUM_CLASSES   # 11 dental classes
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128  # reduced from 512 for small objects like canals
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST    = 0.4
    cfg.MODEL.DEVICE                         = "cuda:0"  # GPU 1 appears as cuda:0

    # ── Input — tuned for 1200x854 periapical X-rays ─────────────────────────
    cfg.INPUT.MIN_SIZE_TRAIN  = (640, 800, 1024)  # multi-scale training
    cfg.INPUT.MAX_SIZE_TRAIN  = 1333
    cfg.INPUT.MIN_SIZE_TEST   = 800
    cfg.INPUT.MAX_SIZE_TEST   = 1333

    # ── Solver — tuned for A100 + 327 training images ────────────────────────
    # A100 has 40–80 GB — batch 4 is safe and faster than batch 2
    cfg.SOLVER.IMS_PER_BATCH  = 4
    cfg.SOLVER.BASE_LR        = 0.0005   # low LR for small medical dataset
    cfg.SOLVER.MAX_ITER       = 10000     # ~24 passes over 327 images at batch 4
    cfg.SOLVER.STEPS          = (7000, 9000)  # LR decay points
    cfg.SOLVER.GAMMA          = 0.1
    cfg.SOLVER.WARMUP_ITERS   = 400
    cfg.SOLVER.WARMUP_FACTOR  = 1.0 / 1000
    cfg.SOLVER.CHECKPOINT_PERIOD = 500   # save every 500 iterations
    cfg.SOLVER.AMP.ENABLED    = True     # mixed precision — A100 supports this natively

    # ── Data loader ──────────────────────────────────────────────────────────
    cfg.DATALOADER.NUM_WORKERS = 4

    # ── Output ───────────────────────────────────────────────────────────────
    cfg.OUTPUT_DIR = OUTPUT_DIR
    cfg.TEST.EVAL_PERIOD = 500

    return cfg


class DentalTrainer(DefaultTrainer):
    """Custom trainer that adds COCO evaluation on the val set."""
    @classmethod
    def build_train_loader(cls, cfg):
        from detectron2.data import build_detection_train_loader, DatasetMapper
        import detectron2.data.transforms as T
        
        # Add extra augmentations here
        mapper = DatasetMapper(cfg, is_train=True, augmentations=[
            T.ResizeShortestEdge(short_edge_length=(640, 800), sample_style='range'),
            #T.RandomFlip(horizontal=True, vertical=True),
            T.RandomFlip(horizontal=True, vertical=False),
T.RandomFlip(horizontal=False, vertical=True),
            T.RandomRotation(angle=[-15, 15]),  # Helps with tilted X-rays
            T.RandomBrightness(0.8, 1.2),       # Helps with different X-ray exposures
            T.RandomContrast(0.8, 1.2),
        ])
        return build_detection_train_loader(cfg, mapper=mapper)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name,
            output_dir=os.path.join(cfg.OUTPUT_DIR, "eval"),
        )


def main():
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("INF-117 Dental Segmentation — Mask R-CNN Training")
    logger.info("=" * 60)

    verify_gpu()
    register_datasets()

    cfg = build_config()

    logger.info(f"Train images:  327")
    logger.info(f"Val images:    109")
    logger.info(f"Classes:       {NUM_CLASSES} — {CLASS_NAMES}")
    logger.info(f"Max iterations: {cfg.SOLVER.MAX_ITER}")
    logger.info(f"Batch size:     {cfg.SOLVER.IMS_PER_BATCH}")
    logger.info(f"Learning rate:  {cfg.SOLVER.BASE_LR}")
    logger.info(f"Output dir:     {OUTPUT_DIR}")
    logger.info("-" * 60)

    trainer = DentalTrainer(cfg)
    trainer.resume_or_load(resume=False)  # set resume=True to continue from checkpoint

    logger.info("Starting training...")
    trainer.train()
    logger.info("Training complete. Best weights saved to output/model_final.pth")


if __name__ == "__main__":
    main()