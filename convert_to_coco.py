import os
import json
import shutil
import random
import re
from PIL import Image
from datetime import datetime

def parse_yaml_manually(file_path):
    """Parses names from data.yaml without yaml dependency."""
    names = []
    if not os.path.exists(file_path): return names
    with open(file_path, 'r') as f:
        content = f.read()
        match = re.search(r"names:\s*\[(.*?)\]", content, re.DOTALL)
        if match:
            names = [n.strip().strip("'").strip('"') for n in match.group(1).split(',')]
    return names

def calculate_polygon_area(points):
    """Shoelace formula for polygon area."""
    # points: [x1, y1, x2, y2, ...]
    area = 0.0
    n = len(points) // 2
    for i in range(n):
        x1, y1 = points[2*i], points[2*i+1]
        x2, y2 = points[2*((i+1)%n)], points[2*((i+1)%n)+1]
        area += (x1 * y2 - x2 * y1)
    return abs(area) / 2.0

def get_bbox(points):
    """[x, y, width, height] from polygon points."""
    xs = points[0::2]
    ys = points[1::2]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return [round(min_x, 2), round(min_y, 2), round(max_x - min_x, 2), round(max_y - min_y, 2)]

def convert_to_coco():
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    IMAGE_DIR = os.path.join(BASE_DIR, "images")
    LABEL_DIR = os.path.join(BASE_DIR, "labels")
    YAML_PATH = os.path.join(BASE_DIR, "data.yaml")
    
    OUTPUT_DIR = os.path.join(BASE_DIR, "dataset")
    ANNOTATION_DIR = os.path.join(OUTPUT_DIR, "annotations")
    
    # Categories
    class_names = parse_yaml_manually(YAML_PATH)
    categories = [{"id": i, "name": name, "supercategory": "tooth_part"} for i, name in enumerate(class_names)]
    
    # List images and their primary class for stratification
    image_files = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpeg', '.jpg', '.png'))])
    
    # Map image to classes present
    img_to_classes = {}
    for img_file in image_files:
        label_file = os.path.splitext(img_file)[0] + ".txt"
        label_path = os.path.join(LABEL_DIR, label_file)
        classes = set()
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.split()
                    if parts: classes.add(int(parts[0]))
        img_to_classes[img_file] = list(classes)

    # Simplified Stratification: Shuffle and split, ensure class 7 is balanced
    # Find images with class 7 (Palatal Canal)
    rare_class_imgs = [img for img, classes in img_to_classes.items() if 7 in classes]
    other_imgs = [img for img in image_files if img not in rare_class_imgs]
    
    random.seed(42)
    random.shuffle(rare_class_imgs)
    random.shuffle(other_imgs)
    
    # 60/20/20 split
    train_idx_rare = int(len(rare_class_imgs) * 0.6)
    val_idx_rare = int(len(rare_class_imgs) * 0.8)
    
    train_idx_other = int(len(other_imgs) * 0.6)
    val_idx_other = int(len(other_imgs) * 0.8)
    
    train_imgs = rare_class_imgs[:train_idx_rare] + other_imgs[:train_idx_other]
    val_imgs = rare_class_imgs[train_idx_rare:val_idx_rare] + other_imgs[train_idx_other:val_idx_other]
    test_imgs = rare_class_imgs[val_idx_rare:] + other_imgs[val_idx_other:]
    
    # Global annotation ID
    ann_id_counter = 0

    for split_name, split_files in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
        coco_output = {
            "info": {
                "description": f"Dental Dataset {split_name} split",
                "date_created": datetime.now().strftime("%Y/%m/%d")
            },
            "images": [],
            "annotations": [],
            "categories": categories
        }
        
        target_img_dir = os.path.join(OUTPUT_DIR, "images", split_name)
        os.makedirs(target_img_dir, exist_ok=True)
        
        print(f"Processing {split_name} split ({len(split_files)} images)...")
        
        for img_id, img_file in enumerate(split_files):
            img_path = os.path.join(IMAGE_DIR, img_file)
            shutil.copy(img_path, os.path.join(target_img_dir, img_file))
            
            with Image.open(img_path) as img:
                w, h = img.size
            
            coco_output["images"].append({
                "id": img_id,
                "file_name": img_file,
                "width": w,
                "height": h
            })
            
            label_file = os.path.splitext(img_file)[0] + ".txt"
            label_path = os.path.join(LABEL_DIR, label_file)
            
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 7: continue # Class + 3 points (6 values)
                        
                        class_id = int(parts[0])
                        norm_points = [float(x) for x in parts[1:]]
                        
                        # Denormalize
                        pixel_points = []
                        for i in range(0, len(norm_points), 2):
                            pixel_points.append(round(norm_points[i] * w, 2))
                            pixel_points.append(round(norm_points[i+1] * h, 2))
                        
                        area = calculate_polygon_area(pixel_points)
                        if area <= 0:
                            print(f"Warning: Skipping zero-area annotation for image {img_file}")
                            continue

                        bbox = get_bbox(pixel_points)
                        
                        coco_output["annotations"].append({
                            "id": ann_id_counter,
                            "image_id": img_id,
                            "category_id": class_id,
                            "segmentation": [pixel_points],
                            "area": round(area, 2),
                            "bbox": bbox,
                            "iscrowd": 0
                        })
                        ann_id_counter += 1
                        
        with open(os.path.join(ANNOTATION_DIR, f"{split_name}.json"), 'w') as f:
            json.dump(coco_output, f, indent=2)

    print("Conversion complete.")

if __name__ == "__main__":
    convert_to_coco()
