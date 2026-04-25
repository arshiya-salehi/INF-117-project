import os
import re
import subprocess

def get_image_dimensions(image_path):
    """Uses the built-in Mac 'sips' tool to get dimensions without PIL."""
    try:
        cmd = ["sips", "-g", "pixelWidth", "-g", "pixelHeight", image_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        output = result.stdout
        width = re.search(r"pixelWidth: (\d+)", output).group(1)
        height = re.search(r"pixelHeight: (\d+)", output).group(1)
        return (int(width), int(height))
    except:
        return None

def parse_yaml_manually(file_path):
    """Parses the data.yaml file manually to avoid 'yaml' dependency."""
    names = []
    if not os.path.exists(file_path):
        return names
        
    with open(file_path, 'r') as f:
        content = f.read()
        # Look for the names list: names: ['a', 'b', ...]
        match = re.search(r"names:\s*\[(.*?)\]", content, re.DOTALL)
        if match:
            raw_names = match.group(1)
            # Split and clean up quotes/whitespace
            names = [n.strip().strip("'").strip('"') for n in raw_names.split(',')]
    return names

def analyze_dataset(data_yaml_path, images_dir, labels_dir):
    class_names = parse_yaml_manually(data_yaml_path)
    num_classes = len(class_names)
    
    image_extensions = ('.jpeg', '.jpg', '.png', '.webp')
    image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(image_extensions)])
    total_images = len(image_files)
    
    if total_images == 0:
        print("No images found in images folder.")
        return

    total_instances = 0
    annotations_per_image = []
    points_per_annotation = []
    empty_label_files = []
    image_dims = set()
    
    class_stats = {i: {
        'name': class_names[i] if i < len(class_names) else f"Class_{i}", 
        'instances': 0, 
        'images': set(), 
        'multi_instance_imgs': 0
    } for i in range(num_classes)}
    
    print(f"Analyzing {total_images} images (Zero-dependency mode)...")

    for img_file in image_files:
        # Get dimensions using sips (Mac tool)
        dim = get_image_dimensions(os.path.join(images_dir, img_file))
        if dim:
            image_dims.add(dim)
            
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_file)
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            
            num_ann = len(lines)
            annotations_per_image.append(num_ann)
            if num_ann == 0:
                empty_label_files.append(label_file)
                
            img_class_counts = {}
            for line in lines:
                parts = line.split()
                if not parts: continue
                try:
                    cid = int(parts[0])
                    total_instances += 1
                    if cid in class_stats:
                        class_stats[cid]['instances'] += 1
                        class_stats[cid]['images'].add(img_file)
                        img_class_counts[cid] = img_class_counts.get(cid, 0) + 1
                    points_per_annotation.append((len(parts) - 1) // 2)
                except:
                    continue
            
            for cid, count in img_class_counts.items():
                if count > 1:
                    class_stats[cid]['multi_instance_imgs'] += 1
        else:
            empty_label_files.append(label_file)
            annotations_per_image.append(0)

    # Calculate Aggregates
    avg_ann = sum(annotations_per_image)/total_images if total_images > 0 else 0
    max_ann = max(annotations_per_image) if annotations_per_image else 0
    min_ann = min(annotations_per_image) if annotations_per_image else 0
    avg_pts = sum(points_per_annotation)/total_instances if total_instances > 0 else 0
    max_pts = max(points_per_annotation) if points_per_annotation else 0
    
    is_uniform = len(image_dims) == 1
    dims_str = f"{list(image_dims)[0]} (Uniform)" if is_uniform else f"Mixed ({len(image_dims)} unique sizes)"

    # Print Report
    print("\n" + "="*45)
    print(" DATASET SUMMARY")
    print("="*45)
    print(f"{'Total images:':<35} {total_images}")
    print(f"{'Total annotated instances:':<35} {total_instances}")
    print(f"{'Avg. annotations per image:':<35} {avg_ann:.2f}")
    print(f"{'Max/Min annotations per image:':<35} {max_ann} / {min_ann}")
    print(f"{'Image dimensions:':<35} {dims_str}")
    print(f"{'Avg. polygon points/annotation:':<35} {avg_pts:.2f}")
    print(f"{'Max polygon points/annotation:':<35} {max_pts}")
    print(f"{'Empty label files:':<35} {len(empty_label_files)}")
    
    print("\n" + "="*45)
    print(f"{'ID':<3} {'Class Name':<20} { 'Instances':<10} {'Images':<8} {'Multi-Inst'}")
    print("-" * 45)
    for i in range(num_classes):
        s = class_stats[i]
        print(f"{i:<3} {s['name']:<20} {s['instances']:<10} {len(s['images']):<8} {s['multi_instance_imgs']}")

if __name__ == "__main__":
    analyze_dataset('./data.yaml', './images', './labels')
