import argparse
import os
from typing import List

import numpy as np
import faiss

from config import DATASET_DIR, IMAGES_DIR, METADATA_CSV, MODEL_ID, USE_FP16, BATCH_SIZE, INDEX_PATH, EMB_PATH, META_PATH, INDEX_TYPE, N_LIST, N_PROBE
from embedding import load_model, encode_images
from io_utils import scan_images, load_metadata, normalize_image_path, write_metadata_jsonl, ensure_dir


def build_faiss_index(embeddings: np.ndarray, index_type: str = "flat_ip", n_list: int = 100, n_probe: int = 10):
    dim = embeddings.shape[1]
    if index_type == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, n_list, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)
        index.add(embeddings)
        index.nprobe = n_probe
    else:
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default=DATASET_DIR)
    parser.add_argument("--images_dir", default=IMAGES_DIR)
    parser.add_argument("--metadata_csv", default=METADATA_CSV)
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--index_path", default=INDEX_PATH)
    parser.add_argument("--emb_path", default=EMB_PATH)
    parser.add_argument("--meta_path", default=META_PATH)
    parser.add_argument("--index_type", default=INDEX_TYPE)
    parser.add_argument("--n_list", type=int, default=N_LIST)
    parser.add_argument("--n_probe", type=int, default=N_PROBE)
    args = parser.parse_args()

    images_root = args.images_dir or os.path.join(args.dataset_dir, "images")
    image_paths = scan_images(images_root)
    if not image_paths:
        raise RuntimeError(f"No images found in {images_root}")

    meta_map = load_metadata(args.metadata_csv)
    records = []
    for p in image_paths:
        key = normalize_image_path(p)
        rec = {"image_path": p, "report": ""}
        if key in meta_map:
            rec["report"] = meta_map[key].get("report", "")
        records.append(rec)

    model, processor, device = load_model(args.model_id, use_fp16=USE_FP16)
    embeddings = encode_images(model, processor, image_paths, device, args.batch_size)
    ensure_dir(os.path.dirname(args.emb_path))
    np.save(args.emb_path, embeddings)
    write_metadata_jsonl(args.meta_path, records)

    index = build_faiss_index(embeddings, args.index_type, args.n_list, args.n_probe)
    ensure_dir(os.path.dirname(args.index_path))
    faiss.write_index(index, args.index_path)

    print("Saved:")
    print(args.emb_path)
    print(args.meta_path)
    print(args.index_path)


if __name__ == "__main__":
    main()
