"""
性能评估脚本
用于 writeup 和视频演示的量化指标
"""
import argparse
import time
import json
import numpy as np
import faiss
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm

from config import INDEX_PATH, META_PATH, MODEL_ID, USE_FP16, TOP_K
from embedding import load_model, _extract_features
from io_utils import read_metadata_jsonl
from PIL import Image


class PerformanceEvaluator:
    def __init__(self, index_path: str, meta_path: str, model_id: str):
        print("Loading index and model...")
        self.index = faiss.read_index(index_path)
        self.meta = read_metadata_jsonl(meta_path)
        self.model, self.processor, self.device = load_model(model_id, use_fp16=USE_FP16)
        print(f"✅ Loaded {len(self.meta)} images in index")
    
    def measure_retrieval_latency(self, query_paths: List[str], top_k: int = 3, n_runs: int = 10):
        """测量检索延迟"""
        print(f"\n{'='*50}")
        print("Retrieval Latency Test")
        print(f"{'='*50}")
        
        # 预先提取特征（排除特征提取时间）
        print("Extracting query features...")
        query_features = []
        for path in tqdm(query_paths):
            img = Image.open(path).convert("RGB")
            feat = _extract_features(self.model, self.processor, [img], self.device)
            query_features.append(feat)
        query_features = np.concatenate(query_features, axis=0).astype(np.float32)
        
        # 测量纯检索时间
        latencies = []
        for _ in range(n_runs):
            start = time.time()
            scores, idxs = self.index.search(query_features, top_k)
            latencies.append((time.time() - start) / len(query_paths))
        
        avg_latency = np.mean(latencies) * 1000  # 转毫秒
        std_latency = np.std(latencies) * 1000
        
        print(f"Average retrieval time: {avg_latency:.2f} ± {std_latency:.2f} ms per query")
        print(f"Throughput: {1000/avg_latency:.1f} queries/second")
        return {"avg_ms": avg_latency, "std_ms": std_latency}
    
    def measure_feature_extraction_time(self, image_paths: List[str], batch_size: int = 4):
        """测量特征提取时间"""
        print(f"\n{'='*50}")
        print("Feature Extraction Time Test")
        print(f"{'='*50}")
        
        times = []
        for i in tqdm(range(0, len(image_paths), batch_size)):
            batch = image_paths[i:i+batch_size]
            images = [Image.open(p).convert("RGB") for p in batch]
            
            start = time.time()
            _ = _extract_features(self.model, self.processor, images, self.device)
            times.append((time.time() - start) / len(batch))
        
        avg_time = np.mean(times) * 1000
        std_time = np.std(times) * 1000
        
        print(f"Average feature extraction time: {avg_time:.2f} ± {std_time:.2f} ms per image")
        print(f"Batch size: {batch_size}")
        return {"avg_ms": avg_time, "std_ms": std_time, "batch_size": batch_size}
    
    def calculate_mAP(self, test_cases: List[Dict], top_k: int = 10) -> float:
        """
        计算 mAP (mean Average Precision)
        test_cases format: [{"query_path": "...", "relevant_labels": ["Pneumonia", ...]}, ...]
        """
        print(f"\n{'='*50}")
        print("Calculating mAP@{top_k}")
        print(f"{'='*50}")

        average_precisions = []

        for case in tqdm(test_cases):
            query_path = case["query_path"]
            relevant_labels = set(case["relevant_labels"])

            # 检索
            img = Image.open(query_path).convert("RGB")
            q_feat = _extract_features(self.model, self.processor, [img], self.device)
            scores, idxs = self.index.search(q_feat.astype(np.float32), min(top_k, len(self.meta)))

            # 计算每个位置的 precision
            precision_sum = 0.0
            relevant_count = 0

            for i, idx in enumerate(idxs[0]):
                if 0 <= idx < len(self.meta):
                    label = self.meta[idx].get("label", "")
                    if label in relevant_labels:
                        relevant_count += 1
                        precision_at_i = relevant_count / (i + 1)
                        precision_sum += precision_at_i

            if relevant_count > 0:
                ap = precision_sum / len(relevant_labels)
            else:
                ap = 0.0

            average_precisions.append(ap)

        mAP = np.mean(average_precisions)
        print(f"mAP@{top_k}: {mAP:.4f}")
        return mAP

    def calculate_nDCG(self, test_cases: List[Dict], top_k: int = 10) -> float:
        """
        计算 NDCG (Normalized Discounted Cumulative Gain)
        test_cases format: [{"query_path": "...", "relevant_labels": ["Pneumonia", ...]}, ...]
        """
        print(f"\n{'='*50}")
        print("Calculating NDCG@{top_k}")
        print(f"{'='*50}")

        ndcg_scores = []

        for case in tqdm(test_cases):
            query_path = case["query_path"]
            relevant_labels = set(case["relevant_labels"])

            # 检索
            img = Image.open(query_path).convert("RGB")
            q_feat = _extract_features(self.model, self.processor, [img], self.device)
            scores, idxs = self.index.search(q_feat.astype(np.float32), min(top_k, len(self.meta)))

            # 计算 DCG
            dcg = 0.0
            for i, idx in enumerate(idxs[0]):
                if 0 <= idx < len(self.meta):
                    label = self.meta[idx].get("label", "")
                    if label in relevant_labels:
                        dcg += 1.0 / np.log2(i + 2)  # i+2 因为 log2(1)=0

            # 计算理想 DCG (IDCG)
            idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_labels), top_k)))

            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcg_scores.append(ndcg)

        avg_ndcg = np.mean(ndcg_scores)
        print(f"NDCG@{top_k}: {avg_ndcg:.4f}")
        return avg_ndcg

    def evaluate_retrieval_quality(self, test_cases: List[Dict], top_k: int = 3):
        """
        评估检索质量（需要标注的测试集）
        test_cases format: [{"query_path": "...", "relevant_labels": ["Pneumonia", ...]}, ...]
        """
        print(f"\n{'='*50}")
        print("Retrieval Quality Evaluation")
        print(f"{'='*50}")

        precisions = []
        recalls = []

        for case in tqdm(test_cases):
            query_path = case["query_path"]
            relevant_labels = set(case["relevant_labels"])

            # 检索
            img = Image.open(query_path).convert("RGB")
            q_feat = _extract_features(self.model, self.processor, [img], self.device)
            scores, idxs = self.index.search(q_feat.astype(np.float32), top_k)

            # 计算精度
            retrieved_labels = []
            for idx in idxs[0]:
                if 0 <= idx < len(self.meta):
                    label = self.meta[idx].get("label", "")
                    retrieved_labels.append(label)

            retrieved_set = set(retrieved_labels)
            tp = len(relevant_labels & retrieved_set)

            precision = tp / top_k if top_k > 0 else 0
            recall = tp / len(relevant_labels) if len(relevant_labels) > 0 else 0

            precisions.append(precision)
            recalls.append(recall)

        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)

        print(f"Average Precision@{top_k}: {avg_precision:.3f}")
        print(f"Average Recall@{top_k}: {avg_recall:.3f}")

        return {
            "precision": avg_precision,
            "recall": avg_recall,
            "top_k": top_k
        }

    def comprehensive_evaluation(self, test_cases: List[Dict], top_k: int = 10):
        """
        综合评估：Precision@K, Recall@K, mAP, NDCG
        """
        print(f"\n{'='*60}")
        print("📊 Comprehensive Retrieval Evaluation")
        print(f"{'='*60}")

        results = {}

        # Precision@K and Recall@K
        pr_results = self.evaluate_retrieval_quality(test_cases, top_k=top_k)
        results[f"precision@{top_k}"] = pr_results["precision"]
        results[f"recall@{top_k}"] = pr_results["recall"]

        # mAP
        results["mAP"] = self.calculate_mAP(test_cases, top_k=top_k)

        # NDCG
        results["NDCG"] = self.calculate_nDCG(test_cases, top_k=top_k)

        # 汇总
        print(f"\n{'='*60}")
        print("📈 Final Results Summary:")
        print(f"{'='*60}")
        print(f"  Precision@{top_k}: {results[f'precision@{top_k}']:.4f}")
        print(f"  Recall@{top_k}:    {results[f'recall@{top_k}']:.4f}")
        print(f"  mAP@{top_k}:       {results['mAP']:.4f}")
        print(f"  NDCG@{top_k}:      {results['NDCG']:.4f}")
        print(f"{'='*60}")

        return results
    
    def simple_visual_inspection(self, query_path: str, top_k: int = 3):
        """
        简单视觉检查（用于演示）
        返回查询图和相似图的路径，供可视化
        """
        img = Image.open(query_path).convert("RGB")
        q_feat = _extract_features(self.model, self.processor, [img], self.device)
        scores, idxs = self.index.search(q_feat.astype(np.float32), top_k)
        
        results = [{"query": query_path, "query_label": "Query"}]
        for rank, (score, idx) in enumerate(zip(scores[0], idxs[0])):
            if 0 <= idx < len(self.meta):
                item = self.meta[idx]
                results.append({
                    "rank": rank + 1,
                    "score": float(score),
                    "path": item.get("image_path", ""),
                    "label": item.get("label", ""),
                    "report": item.get("report", "")[:100] + "..."
                })
        return results
    
    def measure_memory_usage(self):
        """测量显存/内存使用"""
        import psutil
        import torch
        
        print(f"\n{'='*50}")
        print("Memory Usage")
        print(f"{'='*50}")
        
        # CPU 内存
        process = psutil.Process()
        cpu_mem = process.memory_info().rss / 1024**3  # GB
        print(f"CPU Memory: {cpu_mem:.2f} GB")
        
        # GPU 显存
        if torch.cuda.is_available():
            gpu_mem = torch.cuda.memory_allocated() / 1024**3
            gpu_max = torch.cuda.max_memory_allocated() / 1024**3
            print(f"GPU Memory (current): {gpu_mem:.2f} GB")
            print(f"GPU Memory (peak): {gpu_max:.2f} GB")
        
        return {"cpu_gb": cpu_mem, "gpu_gb": gpu_mem if torch.cuda.is_available() else 0}
    
    def generate_report(self, output_path: str = "./evaluation_report.json"):
        """生成完整评估报告"""
        print(f"\n{'='*50}")
        print("Generating Evaluation Report")
        print(f"{'='*50}")

        report = {
            "dataset_size": len(self.meta),
            "model_id": MODEL_ID,
            "index_type": "FlatIP",
        }

        # 随机选择测试样本
        test_images = [self.meta[i]["image_path"] for i in np.random.choice(len(self.meta), min(20, len(self.meta)), replace=False)]

        # 性能测试
        report["retrieval_latency"] = self.measure_retrieval_latency(test_images[:10], top_k=3)
        report["feature_extraction"] = self.measure_feature_extraction_time(test_images[:10])
        report["memory"] = self.measure_memory_usage()

        # 检索质量评估（如果有标注数据）
        # report.update(self.comprehensive_evaluation(test_cases, top_k=10))

        # 保存
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\n✅ Report saved to {output_path}")
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_path", default=INDEX_PATH)
    parser.add_argument("--meta_path", default=META_PATH)
    parser.add_argument("--model_id", default=MODEL_ID)
    parser.add_argument("--output", default="./evaluation_report.json")
    args = parser.parse_args()
    
    evaluator = PerformanceEvaluator(args.index_path, args.meta_path, args.model_id)
    report = evaluator.generate_report(args.output)
    
    print("\n" + "="*50)
    print("📊 Summary for Write-up:")
    print("="*50)
    print(f"✅ Dataset: {report['dataset_size']} images")
    print(f"✅ Retrieval latency: {report['retrieval_latency']['avg_ms']:.1f}ms")
    print(f"✅ Feature extraction: {report['feature_extraction']['avg_ms']:.1f}ms/image")
    print(f"✅ GPU memory: {report['memory']['gpu_gb']:.1f}GB")
    print("="*50)


if __name__ == "__main__":
    main()
