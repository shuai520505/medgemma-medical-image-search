import argparse
import faiss
import numpy as np
from PIL import Image

from config import INDEX_PATH, META_PATH, MODEL_ID, USE_FP16, TOP_K
from embedding import load_model, _extract_features
from io_utils import read_metadata_jsonl


def search(index_path: str, meta_path: str, model_id: str, image_path: str, top_k: int):
    index = faiss.read_index(index_path)
    meta = read_metadata_jsonl(meta_path)

    model, processor, device = load_model(model_id, use_fp16=USE_FP16)
    image = Image.open(image_path).convert("RGB")
    q = _extract_features(model, processor, [image], device)
    scores, idxs = index.search(q.astype(np.float32), top_k)

    results = []
    for rank, idx in enumerate(idxs[0].tolist()):
        if idx < 0 or idx >= len(meta):
            continue
        item = meta[idx]
        results.append({
            "rank": rank + 1,
            "score": float(scores[0][rank]),
            "image_path": item.get("image_path", ""),
            "report": item.get("report", "")
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_path", default=INDEX_PATH)
    parser.add_argument("--meta_path", default=META_PATH)
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--top_k", type=int, default=TOP_K)
    args = parser.parse_args()

    results = search(args.index_path, args.meta_path, args.model_id, args.image_path, args.top_k)
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
