import csv
import json
import os
from typing import List, Dict, Tuple

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def scan_images(images_dir: str) -> List[str]:
    image_paths = []
    for root, _, files in os.walk(images_dir):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext in IMAGE_EXTS:
                image_paths.append(os.path.join(root, f))
    image_paths.sort()
    return image_paths


def load_metadata(metadata_csv: str) -> Dict[str, Dict]:
    if not metadata_csv or not os.path.exists(metadata_csv):
        return {}
    mapping = {}
    with open(metadata_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            path = row.get("image_path") or row.get("path") or row.get("filepath") or row.get("file")
            if not path:
                continue
            mapping[path] = {
                "report": row.get("report") or row.get("text") or row.get("summary") or ""
            }
    return mapping


def normalize_image_path(p: str) -> str:
    return p.replace("\\", "/")


def write_metadata_jsonl(out_path: str, records: List[Dict]) -> None:
    ensure_dir(os.path.dirname(out_path))
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_metadata_jsonl(meta_path: str) -> List[Dict]:
    items = []
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items
