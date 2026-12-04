import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image
import kagglehub

download_path = Path(kagglehub.dataset_download("khlaifiabilel/military-aircraft-recognition-dataset"))

# Index all images (.jpg / .png)
all_images = list(download_path.rglob("*.jpg")) + list(download_path.rglob("*.png"))
img_by_stem = {img.stem: img for img in all_images}

# Prefer Horizontal Bounding Boxes for standard YOLO detection
hbb_dir = download_path / "Annotations" / "Horizontal Bounding Boxes"
xml_files = list(hbb_dir.glob("*.xml")) if hbb_dir.exists() else list(download_path.rglob("*.xml"))

# Pass 1: Collect every unique aircraft class name across the dataset
class_names_set = set()
for xml_path in xml_files:
    tree = ET.parse(xml_path)
    for obj in tree.getroot().findall("object"):
        name_el = obj.find("name")
        if name_el is not None and name_el.text:
            class_names_set.add(name_el.text.strip())

# Sort alphabetically so class IDs are consistent every run
class_names = sorted(class_names_set)
class_to_id = {name: idx for idx, name in enumerate(class_names)}
print(f"Found {len(class_names)} aircraft classes: {class_names}")

# Pass 2: Convert bounding boxes using each aircraft's specific class ID
annotations = {}
for xml_path in xml_files:
    img_path = img_by_stem.get(xml_path.stem)
    if not img_path:
        continue

    with Image.open(img_path) as im:
        w, h = im.size
    if w <= 0 or h <= 0:
        continue

    tree = ET.parse(xml_path)
    root = tree.getroot()

    lines = []
    for obj in root.findall("object"):
        name_el = obj.find("name")
        box = obj.find("bndbox")
        if name_el is None or not name_el.text or box is None:
            continue

        cls_name = name_el.text.strip()
        cls_id = class_to_id[cls_name]

        if box.find("xmin") is not None:
            xmin, ymin = float(box.find("xmin").text), float(box.find("ymin").text)
            xmax, ymax = float(box.find("xmax").text), float(box.find("ymax").text)
        else:
            xs = [float(box.find(f"x{i}").text) for i in range(4) if box.find(f"x{i}") is not None]
            ys = [float(box.find(f"y{i}").text) for i in range(4) if box.find(f"y{i}") is not None]
            if not xs or not ys:
                continue
            xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)

        xc = max(0.0, min(1.0, ((xmin + xmax) / 2.0) / w))
        yc = max(0.0, min(1.0, ((ymin + ymax) / 2.0) / h))
        bw = max(0.0, min(1.0, (xmax - xmin) / w))
        bh = max(0.0, min(1.0, (ymax - ymin) / h))
        if bw > 0 and bh > 0:
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    if lines:
        annotations[img_path] = lines

# Sample 400 train and 100 val images (500 total)
items = list(annotations.items())
random.seed(42)
random.shuffle(items)
train_items = items[:400]
val_items = items[400:500]

def save_split(split_items, split):
    img_dest = Path(f"dataset/images/{split}")
    lbl_dest = Path(f"dataset/labels/{split}")
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)
    for img_path, yolo_lines in split_items:
        shutil.copy(img_path, img_dest / img_path.name)
        (lbl_dest / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines))

save_split(train_items, "train")
save_split(val_items, "val")

# Automatically write the updated multi-class dataset.yaml
yaml_lines = [
    "path: ./dataset",
    "train: images/train",
    "val: images/val",
    "",
    "names:"
]
for idx, name in enumerate(class_names):
    yaml_lines.append(f"  {idx}: {name}")

Path("dataset.yaml").write_text("\n".join(yaml_lines) + "\n")
print(f"Done! Saved {len(train_items)} train, {len(val_items)} val, and updated dataset.yaml with {len(class_names)} classes.")