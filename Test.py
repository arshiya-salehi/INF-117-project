"""
test.py
=======
Final evaluation on the held-out test set (110 images).
This script should only be run ONCE after training is complete.
Running it multiple times on the test set inflates reported performance.

Outputs:
  - output/test_results/test_report.json   — full metrics report
  - output/test_results/visualizations/    — annotated prediction images
  - output/test_results/test.log           — console log

Usage:
    conda activate inf117_dental
    CUDA_VISIBLE_DEVICES=1 python test.py

    # test a specific checkpoint:
    CUDA_VISIBLE_DEVICES=1 python test.py --weights output/model_0007500.pth

    # skip visualizations (faster):
    CUDA_VISIBLE_DEVICES=1 python test.py --no-vis
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import cv2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import build_detection_test_loader, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.utils.visualizer import Visualizer, ColorMode

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ANN_DIR     = os.path.join(DATASET_DIR, "annotations")
IMG_DIR     = os.path.join(DATASET_DIR, "images")
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
TEST_DIR    = os.path.join(OUTPUT_DIR, "test_results")
VIS_DIR     = os.path.join(TEST_DIR, "visualizations")

os.makedirs(TEST_DIR, exist_ok=True)
os.makedirs(VIS_DIR,  exist_ok=True)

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
            logging.FileHandler(os.path.join(TEST_DIR, "test.log")),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


def register_datasets():
    from detectron2.data import DatasetCatalog
    registered = list(DatasetCatalog)
    if "dental_test" not in registered:
        register_coco_instances(
            "dental_test",
            {},
            os.path.join(ANN_DIR, "test.json"),
            os.path.join(IMG_DIR, "test"),
        )


def build_config(weights_path):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS                     = weights_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES       = NUM_CLASSES
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.4
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST   = 0.5
    cfg.MODEL.DEVICE                      = "cuda:0"
    cfg.INPUT.MIN_SIZE_TEST               = 800
    cfg.INPUT.MAX_SIZE_TEST               = 1333
    cfg.DATASETS.TEST                     = ("dental_test",)
    cfg.OUTPUT_DIR                        = OUTPUT_DIR
    cfg.DATALOADER.NUM_WORKERS            = 4
    return cfg


def format_results(results):
    """Parse COCO evaluator output into a clean dict."""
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

    if "segm" in results and "AP-" + CLASS_NAMES[0] in results["segm"]:
        per_class = {}
        for cls in CLASS_NAMES:
            per_class[cls] = round(results["segm"].get(f"AP-{cls}", -1), 3)
        formatted["per_class_segm_AP"] = per_class

    return formatted


def visualize_predictions(predictor, cfg, logger, max_images=20):
    """
    Run inference on test images and save annotated output images.
    Saves up to max_images visualizations to output/test_results/visualizations/.
    """
    from detectron2.data import DatasetCatalog

    # set class names on the metadata so visualizer can label them
    metadata = MetadataCatalog.get("dental_test")
    metadata.thing_classes = CLASS_NAMES

    dataset_dicts = DatasetCatalog.get("dental_test")
    saved = 0

    for d in dataset_dicts[:max_images]:
        img_path = d["file_name"]
        image    = cv2.imread(img_path)
        if image is None:
            logger.warning(f"Could not read: {img_path}")
            continue

        outputs   = predictor(image)
        instances = outputs["instances"].to("cpu")

        v = Visualizer(
            image[:, :, ::-1],           # BGR → RGB for visualizer
            metadata=metadata,
            scale=1.0,
            instance_mode=ColorMode.SEGMENTATION,
        )
        vis_out = v.draw_instance_predictions(instances)
        result  = vis_out.get_image()[:, :, ::-1]  # RGB → BGR for OpenCV

        out_name = os.path.basename(img_path)
        out_path = os.path.join(VIS_DIR, out_name)
        cv2.imwrite(out_path, result)
        saved += 1

    logger.info(f"Saved {saved} visualizations to {VIS_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        default=os.path.join(OUTPUT_DIR, "model_final.pth"),
        help="Path to trained model weights",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="Skip saving visualization images",
    )
    parser.add_argument(
        "--max-vis",
        type=int,
        default=20,
        help="Maximum number of visualization images to save (default: 20)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Confidence threshold for predictions (default: 0.4)",
    )
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("INF-117 Dental Segmentation — Final Test Evaluation")
    logger.info("=" * 60)
    logger.warning("NOTE: Only run this script once. Running it multiple times")
    logger.warning("on the test set can lead to overfitting to test data.")
    logger.info("")

    if not os.path.exists(args.weights):
        logger.error(f"Weights not found: {args.weights}")
        logger.error("Train the model first with: python train.py")
        sys.exit(1)

    if not torch.cuda.is_available():
        logger.error("No GPU found.")
        sys.exit(1)

    logger.info(f"Weights:       {args.weights}")
    logger.info(f"Test images:   110")
    logger.info(f"Test annots:   1122")
    logger.info(f"Classes:       {NUM_CLASSES}")
    logger.info(f"GPU:           {torch.cuda.get_device_name(0)}")
    logger.info(f"Threshold:     {args.threshold}")
    logger.info("-" * 60)

    register_datasets()
    cfg = build_config(args.weights)
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.threshold

    predictor = DefaultPredictor(cfg)

    # full COCO evaluation on test set
    evaluator   = COCOEvaluator("dental_test", output_dir=TEST_DIR)
    test_loader = build_detection_test_loader(cfg, "dental_test")

    logger.info("Running inference on test set...")
    raw_results = inference_on_dataset(predictor.model, test_loader, evaluator)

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
            note = " ← only 26 training instances" if cls == "Palatal Canal" else ""
            logger.info(f"  {cls:<22}: {ap}{note}")

    # save visualizations
    if not args.no_vis:
        logger.info("")
        logger.info(f"Saving up to {args.max_vis} prediction visualizations...")
        visualize_predictions(predictor, cfg, logger, max_images=args.max_vis)

    # save full report
    report = {
        "timestamp":   datetime.now().isoformat(),
        "weights":     args.weights,
        "test_images": 110,
        "test_annots": 1122,
        "num_classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "threshold":   args.threshold,
        "results":     formatted,
        "raw_results": {k: dict(v) for k, v in raw_results.items()},
    }
    report_path = os.path.join(TEST_DIR, "test_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info("")
    logger.info(f"Report saved to:        {report_path}")
    logger.info(f"Visualizations saved to: {VIS_DIR}")
    logger.info("Test evaluation complete.")


if __name__ == "__main__":
    main()