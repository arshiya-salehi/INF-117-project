"""
predict.py
==========
Run Mask R-CNN inference on a single image or an entire folder.
Saves annotated output images and a JSON file of all predictions.

Usage:
    conda activate inf117_dental

    # single image:
    CUDA_VISIBLE_DEVICES=1 python predict.py --input path/to/image.jpeg

    # folder of images:
    CUDA_VISIBLE_DEVICES=1 python predict.py --input dataset/images/test/

    # adjust confidence threshold:
    CUDA_VISIBLE_DEVICES=1 python predict.py --input path/to/image.jpeg --threshold 0.5

    # use a specific checkpoint:
    CUDA_VISIBLE_DEVICES=1 python predict.py --input path/to/image.jpeg --weights output/model_0005000.pth
"""

import os
import sys
import json
import argparse
import logging
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import cv2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.utils.visualizer import Visualizer, ColorMode
from detectron2.data import MetadataCatalog

# ── PATHS ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PRED_DIR   = os.path.join(OUTPUT_DIR, "predictions")

os.makedirs(PRED_DIR, exist_ok=True)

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

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(__name__)


def build_config(weights_path, threshold):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    ))
    cfg.MODEL.WEIGHTS                     = weights_path
    cfg.MODEL.ROI_HEADS.NUM_CLASSES       = NUM_CLASSES
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = threshold
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST   = 0.5
    cfg.MODEL.DEVICE                      = "cuda:0"
    cfg.INPUT.MIN_SIZE_TEST               = 800
    cfg.INPUT.MAX_SIZE_TEST               = 1333
    return cfg


def collect_images(input_path):
    """Return a list of image file paths from a file or directory."""
    if os.path.isfile(input_path):
        return [input_path]
    elif os.path.isdir(input_path):
        paths = []
        for f in sorted(os.listdir(input_path)):
            if os.path.splitext(f)[1].lower() in IMG_EXTENSIONS:
                paths.append(os.path.join(input_path, f))
        return paths
    else:
        raise FileNotFoundError(f"Input not found: {input_path}")


def run_inference(predictor, image_path, metadata, logger):
    """
    Run inference on one image.
    Returns (annotated_image_bgr, predictions_dict).
    """
    image = cv2.imread(image_path)
    if image is None:
        logger.warning(f"Could not read image: {image_path}")
        return None, None

    outputs   = predictor(image)
    instances = outputs["instances"].to("cpu")

    # annotated visualization
    v = Visualizer(
        image[:, :, ::-1],
        metadata=metadata,
        scale=1.0,
        instance_mode=ColorMode.SEGMENTATION,
    )
    vis_out  = v.draw_instance_predictions(instances)
    vis_img  = vis_out.get_image()[:, :, ::-1]   # RGB → BGR

    # structured prediction data for JSON output
    boxes  = instances.pred_boxes.tensor.numpy().tolist()  if instances.has("pred_boxes")  else []
    scores = instances.scores.numpy().tolist()              if instances.has("scores")       else []
    labels = instances.pred_classes.numpy().tolist()        if instances.has("pred_classes") else []
    masks  = instances.pred_masks.numpy().tolist()          if instances.has("pred_masks")   else []

    predictions = {
        "image_path":  image_path,
        "num_instances": len(scores),
        "instances": [],
    }
    for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
        predictions["instances"].append({
            "instance_id":  i,
            "class_id":     label,
            "class_name":   CLASS_NAMES[label] if label < NUM_CLASSES else "unknown",
            "score":        round(score, 4),
            "bbox_xyxy":    [round(x, 2) for x in box],
            "has_mask":     len(masks) > i,
        })

    return vis_img, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a single image or a folder of images",
    )
    parser.add_argument(
        "--weights",
        default=os.path.join(OUTPUT_DIR, "model_final.pth"),
        help="Path to trained model weights",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Confidence threshold (default: 0.4)",
    )
    parser.add_argument(
        "--output-dir",
        default=PRED_DIR,
        help="Directory to save output images and JSON",
    )
    args = parser.parse_args()

    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("INF-117 Dental Segmentation — Prediction")
    logger.info("=" * 60)

    if not os.path.exists(args.weights):
        logger.error(f"Weights not found: {args.weights}")
        logger.error("Train first: python train.py")
        sys.exit(1)

    if not torch.cuda.is_available():
        logger.error("No GPU found.")
        sys.exit(1)

    image_paths = collect_images(args.input)
    if not image_paths:
        logger.error(f"No images found at: {args.input}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info(f"Images found:  {len(image_paths)}")
    logger.info(f"Weights:       {args.weights}")
    logger.info(f"Threshold:     {args.threshold}")
    logger.info(f"Output dir:    {args.output_dir}")
    logger.info(f"GPU:           {torch.cuda.get_device_name(0)}")
    logger.info("-" * 60)

    cfg = build_config(args.weights, args.threshold)

    # register a dummy dataset so MetadataCatalog has our class names
    dataset_name = "dental_predict"
    from detectron2.data import MetadataCatalog as MC, DatasetCatalog as DC
    if dataset_name not in MC:
        DC.register(dataset_name, lambda: [])
        MC.get(dataset_name).thing_classes = CLASS_NAMES

    metadata  = MC.get(dataset_name)
    predictor = DefaultPredictor(cfg)

    all_predictions = []
    processed = 0

    for img_path in image_paths:
        logger.info(f"Processing: {os.path.basename(img_path)}")
        vis_img, preds = run_inference(predictor, img_path, metadata, logger)

        if vis_img is None:
            continue

        # save annotated image
        out_name = "pred_" + os.path.basename(img_path)
        if not out_name.lower().endswith((".jpg", ".jpeg", ".png")):
            out_name += ".jpg"
        cv2.imwrite(os.path.join(args.output_dir, out_name), vis_img)

        n = preds["num_instances"]
        logger.info(f"  → {n} instance(s) detected")
        for inst in preds["instances"]:
            logger.info(
                f"     [{inst['class_name']}] score={inst['score']:.3f}"
            )

        all_predictions.append(preds)
        processed += 1

    # save all predictions to JSON
    output = {
        "timestamp":    datetime.now().isoformat(),
        "weights":      args.weights,
        "threshold":    args.threshold,
        "total_images": processed,
        "class_names":  CLASS_NAMES,
        "predictions":  all_predictions,
    }
    json_path = os.path.join(args.output_dir, "predictions.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)

    logger.info("")
    logger.info(f"Processed {processed}/{len(image_paths)} images")
    logger.info(f"Predictions saved to: {json_path}")
    logger.info(f"Images saved to:      {args.output_dir}")


if __name__ == "__main__":
    main()