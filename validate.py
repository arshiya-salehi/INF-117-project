"""
validate.py
===========
Runs full COCO evaluation on the validation set using a trained Mask R-CNN model.
Produces per-class AP, mAP@50, mAP@50:95, segmentation metrics, and saves
a detailed JSON report to output/val_results/.

Usage:
    conda activate inf117_dental
    CUDA_VISIBLE_DEVICES=1 python validate.py

    # validate a specific checkpoint:
    CUDA_VISIBLE_DEVICES=1 python validate.py --weights output/model_0005000.pth
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ANN_DIR     = os.path.join(DATASET_DIR, "annotations")
IMG_DIR     = os.path.join(DATASET_DIR, "images")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
VAL_DIR     = os.path.join(OUTPUT_DIR, "val_results")

os.makedirs(VAL_DIR, exist_ok=True)

CLASS_NAMES = [
    "Apical Lesion",
    "Main Root",
    "Main Canal",
    "Mesial Root",
    "Mesial Canal",
    "Distal Root",
    "Distal Canal",
    "Palatal Canal",
    "Palatal Root",
    "Root Canal Filling",
    "decay",
]
NUM_CLASSES = len(CLASS_NAMES)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(VAL_DIR, "validate.log")),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def register_datasets():
    from detectron2.data import DatasetCatalog
    registered = list(DatasetCatalog)
    if "dental_val" not in registered:
        register_coco_instances(
            "dental_val",
            {},
            os.path.join(ANN_DIR, "val.json"),
            os.path.join(IMG_DIR, "val"),
        )


def build_config(weights_path):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS                     = weights_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES       = NUM_CLASSES
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.4   # confidence threshold
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST   = 0.5   # NMS threshold
    cfg.MODEL.DEVICE                      = "cuda:0"
    cfg.INPUT.MIN_SIZE_TEST               = 800
    cfg.INPUT.MAX_SIZE_TEST               = 1333
    cfg.DATASETS.TEST                     = ("dental_val",)
    cfg.OUTPUT_DIR                        = OUTPUT_DIR
    cfg.DATALOADER.NUM_WORKERS            = 4
    return cfg


def format_results(results):
    """
    Parse raw COCO evaluator output into a clean, readable dict.
    results is a dict with keys like 'bbox' and 'segm', each containing
    AP metrics from pycocotools.
    """
    formatted = {}

    for task in ["bbox", "segm"]:
        if task not in results:
            continue
        m = results[task]
        formatted[task] = {
            "mAP@50:95": round(m.get("AP",   -1), 3),
            "mAP@50":    round(m.get("AP50",  -1), 3),
            "mAP@75":    round(m.get("AP75",  -1), 3),
            "AP_small":  round(m.get("APs",   -1), 3),
            "AP_medium": round(m.get("APm",   -1), 3),
            "AP_large":  round(m.get("APl",   -1), 3),
        }

    # per-class segmentation AP if available
    if "segm" in results and "AP-" + CLASS_NAMES[0] in results["segm"]:
        per_class = {}
        for cls in CLASS_NAMES:
            key = f"AP-{cls}"
            per_class[cls] = round(results["segm"].get(key, -1), 3)
        formatted["per_class_segm_AP"] = per_class

    return formatted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        default=os.path.join(OUTPUT_DIR, "model_final.pth"),
        help="Path to trained model weights (.pth file)",
    )
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("INF-117 Dental Segmentation — Validation")
    logger.info("=" * 60)

    if not os.path.exists(args.weights):
        logger.error(f"Weights not found: {args.weights}")
        logger.error("Train the model first with: python train.py")
        sys.exit(1)

    if not torch.cuda.is_available():
        logger.error("No GPU found.")
        sys.exit(1)

    logger.info(f"Weights:    {args.weights}")
    logger.info(f"Val images: 109")
    logger.info(f"GPU:        {torch.cuda.get_device_name(0)}")

    register_datasets()
    cfg = build_config(args.weights)

    # run full COCO evaluation
    evaluator  = COCOEvaluator("dental_val", output_dir=VAL_DIR)
    val_loader = build_detection_test_loader(cfg, "dental_val")
    predictor  = DefaultPredictor(cfg)

    logger.info("Running inference on validation set...")
    raw_results = inference_on_dataset(predictor.model, val_loader, evaluator)

    # format and display
    formatted = format_results(raw_results)

    logger.info("")
    logger.info("── Bounding box metrics ──────────────────────────────")
    if "bbox" in formatted:
        for k, v in formatted["bbox"].items():
            logger.info(f"  {k:<20}: {v}")

    logger.info("")
    logger.info("── Segmentation metrics ──────────────────────────────")
    if "segm" in formatted:
        for k, v in formatted["segm"].items():
            logger.info(f"  {k:<20}: {v}")

    if "per_class_segm_AP" in formatted:
        logger.info("")
        logger.info("── Per-class segmentation AP ─────────────────────────")
        for cls, ap in formatted["per_class_segm_AP"].items():
            status = " ← RARE CLASS" if cls == "Palatal Canal" else ""
            logger.info(f"  {cls:<22}: {ap}{status}")

    # save report to JSON
    report = {
        "timestamp":    datetime.now().isoformat(),
        "weights":      args.weights,
        "val_images":   109,
        "val_annots":   1093,
        "num_classes":  NUM_CLASSES,
        "class_names":  CLASS_NAMES,
        "results":      formatted,
        "raw_results":  {k: dict(v) for k, v in raw_results.items()},
    }
    report_path = os.path.join(VAL_DIR, "val_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("")
    logger.info(f"Report saved to: {report_path}")
    logger.info("Validation complete.")


if __name__ == "__main__":
    main()