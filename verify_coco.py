import os
import json
from PIL import Image

def verify_coco(split_name, base_dir=None):
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    
    json_path = os.path.join(base_dir, "annotations", f"{split_name}.json")
    img_dir = os.path.join(base_dir, "images", split_name)
    
    print(f"\n--- Verifying {split_name}.json ---")
    
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    errors = []
    
    # 1. ID Uniqueness
    img_ids = [img['id'] for img in data['images']]
    if len(img_ids) != len(set(img_ids)):
        errors.append("Duplicate image IDs found.")
        
    ann_ids = [ann['id'] for ann in data['annotations']]
    if len(ann_ids) != len(set(ann_ids)):
        errors.append("Duplicate annotation IDs found.")
        
    # 2. Field presence and derivations
    for i, ann in enumerate(data['annotations']):
        if 'bbox' not in ann or len(ann['bbox']) != 4:
            errors.append(f"Annotation {ann['id']} missing or invalid bbox.")
        if 'area' not in ann or ann['area'] <= 0:
            errors.append(f"Annotation {ann['id']} has invalid area: {ann.get('area')}")
        if 'segmentation' not in ann or not isinstance(ann['segmentation'][0], list):
            errors.append(f"Annotation {ann['id']} invalid segmentation format.")
        
        # 3. Polygon validation (min 6 values)
        poly = ann['segmentation'][0]
        if len(poly) < 6:
            errors.append(f"Annotation {ann['id']} polygon has only {len(poly)} values.")
            

    # 4. Dimension Mismatch & TXT Cross-Check
    orig_labels_dir = os.path.join(os.path.dirname(base_dir), "labels")
    
    # Map image IDs to their annotations for easier lookup
    img_to_anns = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns: img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    for img_meta in data['images']:
        img_path = os.path.join(img_dir, img_meta['file_name'])
        if not os.path.exists(img_path):
            errors.append(f"Image file not found: {img_meta['file_name']}")
            continue
            
        # Verify Dimensions
        with Image.open(img_path) as img:
            real_w, real_h = img.size
            if real_w != img_meta['width'] or real_h != img_meta['height']:
                errors.append(f"Dimension mismatch for {img_meta['file_name']}: "
                              f"JSON ({img_meta['width']}x{img_meta['height']}) vs Actual ({real_w}x{real_h})")

        # Cross-check with original .txt (if exists)
        txt_name = os.path.splitext(img_meta['file_name'])[0] + ".txt"
        txt_path = os.path.join(orig_labels_dir, txt_name)
        
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                txt_lines = [l.strip() for l in f if l.strip()]
            
            json_anns = img_to_anns.get(img_meta['id'], [])
            
            if len(txt_lines) != len(json_anns):
                errors.append(f"Instance count mismatch for {img_meta['file_name']}: "
                              f"TXT ({len(txt_lines)}) vs JSON ({len(json_anns)})")
            else:
                # Basic class ID match check (order might differ, but we check if all classes are present)
                txt_classes = sorted([int(line.split()[0]) for line in txt_lines])
                json_classes = sorted([ann['category_id'] for ann in json_anns])
                if txt_classes != json_classes:
                    errors.append(f"Class mismatch for {img_meta['file_name']}: TXT {txt_classes} vs JSON {json_classes}")

    # 5. Summary
    if not errors:
        print(f"PASS: {split_name}.json is valid.")
        print(f"      Total Images: {len(data['images'])}")
        print(f"      Total Annotations: {len(data['annotations'])}")
    else:
        print(f"FAIL: Found {len(errors)} errors.")
        for err in errors[:10]: # Print first 10
            print(f"  - {err}")
        if len(errors) > 10:
            print(f"  - ... and {len(errors)-10} more.")

if __name__ == "__main__":
    verify_coco("train")
    verify_coco("val")
    verify_coco("test")
