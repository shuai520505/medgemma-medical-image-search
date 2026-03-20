"""
数据预处理脚本
为MedGemma Vision Search项目准备Chest X-Ray多疾病数据集
支持 MIMIC-CXR / RSNA / ChestX-ray14 数据集
"""
import os
import json
import argparse
import csv
import random
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict
from PIL import Image
from tqdm import tqdm


# ========== 数据集配置 ==========
DATASET_CONFIGS = {
    "mimic-cxr": {
        "images_dir": "/kaggle/input/mimic-cxr-jpg/files",
        "metadata_file": "/kaggle/input/mimic-cxr-jpg/mimic-cxr-2.0.0-metadata.csv",
        "reports_dir": "/kaggle/input/mimic-cxr-jpg/files",
        "has_reports": True
    },
    "rsna": {
        "images_dir": "/kaggle/input/rsna-pneumonia-detection-challenge/stage_2_train_images",
        "labels_file": "/kaggle/input/rsna-pneumonia-detection-challenge/stage_2_train_labels.csv",
        "has_reports": False
    },
    "chestxray14": {
        "images_dir": "/kaggle/input/nih-chest-xrays/images",
        "labels_file": "/kaggle/input/nih-chest-xrays/Data_Entry_2017.csv",
        "has_reports": False
    }
}


# ========== 报告模板（用于无报告数据集） ==========
REPORT_TEMPLATES = {
    "Pneumonia": "Findings: Consolidation and airspace opacity in the lung fields consistent with pneumonia. Impression: Pneumonia.",
    "Effusion": "Findings: Pleural effusion noted. Impression: Pleural effusion, recommend clinical correlation.",
    "Atelectasis": "Findings: Volume loss and increased opacity suggesting atelectasis. Impression: Atelectasis.",
    "Cardiomegaly": "Findings: Enlarged cardiac silhouette. Impression: Cardiomegaly.",
    "Nodule": "Findings: Nodular opacity identified. Impression: Pulmonary nodule, recommend follow-up.",
    "Pneumothorax": "Findings: Pneumothorax present. Impression: Pneumothorax.",
    "Mass": "Findings: Mass lesion identified. Impression: Lung mass, further evaluation needed.",
    "Infiltration": "Findings: Infiltrative changes in the lung parenchyma. Impression: Pulmonary infiltration.",
    "Normal": "Findings: Clear lungs without acute abnormality. Heart size is normal. No pleural effusion or pneumothorax. Impression: Normal chest radiograph.",
    "No Finding": "Findings: No acute cardiopulmonary process. Impression: Normal study."
}


class DatasetPreprocessor:
    def __init__(self, dataset_name: str, output_dir: str, sample_size: int = 2000):
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)
        self.sample_size = sample_size
        self.config = DATASET_CONFIGS.get(dataset_name)
        
        if not self.config:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def process(self):
        print(f"Processing {self.dataset_name} dataset...")
        
        if self.dataset_name == "mimic-cxr":
            return self._process_mimic()
        elif self.dataset_name == "rsna":
            return self._process_rsna()
        elif self.dataset_name == "chestxray14":
            return self._process_chestxray14()
    
    def _process_rsna(self) -> List[Dict]:
        """处理 RSNA Pneumonia 数据集"""
        print("Loading RSNA labels...")
        labels_file = self.config["labels_file"]
        images_dir = Path(self.config["images_dir"])
        
        # 读取标签
        labels_map = defaultdict(list)
        with open(labels_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                patient_id = row['patientId']
                target = int(float(row.get('Target', 0)))
                labels_map[patient_id].append(target)
        
        # 构建样本
        samples = []
        for patient_id, targets in tqdm(labels_map.items()):
            img_path = images_dir / f"{patient_id}.dcm"
            # RSNA 用 DICOM，转 JPG（或直接找 JPG 版本）
            jpg_path = images_dir / f"{patient_id}.jpg"
            if not jpg_path.exists() and not img_path.exists():
                continue
            
            label = "Pneumonia" if 1 in targets else "Normal"
            report = REPORT_TEMPLATES.get(label, "No report available.")
            
            samples.append({
                "image_path": str(jpg_path if jpg_path.exists() else img_path),
                "label": label,
                "report": report
            })
        
        # 分层采样
        samples = self._stratified_sample(samples, key="label")
        print(f"Sampled {len(samples)} images from RSNA")
        return samples
    
    def _process_chestxray14(self) -> List[Dict]:
        """处理 ChestX-ray14 数据集"""
        print("Loading ChestX-ray14 labels...")
        labels_file = self.config["labels_file"]
        images_dir = Path(self.config["images_dir"])
        
        samples = []
        with open(labels_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in tqdm(reader):
                img_name = row['Image Index']
                img_path = images_dir / img_name
                if not img_path.exists():
                    continue
                
                finding = row.get('Finding Labels', 'No Finding')
                # 取第一个标签（可能有多个）
                label = finding.split('|')[0]
                report = REPORT_TEMPLATES.get(label, f"Findings: {finding}. Impression: See findings.")
                
                samples.append({
                    "image_path": str(img_path),
                    "label": label,
                    "report": report
                })
        
        # 分层采样
        samples = self._stratified_sample(samples, key="label")
        print(f"Sampled {len(samples)} images from ChestX-ray14")
        return samples
    
    def _process_mimic(self) -> List[Dict]:
        """处理 MIMIC-CXR 数据集（有真实报告）"""
        print("⚠️  MIMIC-CXR 预处理较复杂，建议手动处理或使用简化版")
        print("简化方案：先用 RSNA 验证流程，后续再接入 MIMIC-CXR")
        # 这里提供骨架，实际需根据 MIMIC-CXR 具体结构调整
        return []
    
    def _stratified_sample(self, samples: List[Dict], key: str) -> List[Dict]:
        """分层采样"""
        # 按标签分组
        groups = defaultdict(list)
        for s in samples:
            groups[s[key]].append(s)
        
        # 计算每组采样数
        total = sum(len(g) for g in groups.values())
        sampled = []
        for label, group in groups.items():
            n = min(len(group), int(self.sample_size * len(group) / total))
            sampled.extend(random.sample(group, n))
        
        # 如果不足，随机补充
        if len(sampled) < self.sample_size:
            remaining = [s for s in samples if s not in sampled]
            sampled.extend(random.sample(remaining, min(len(remaining), self.sample_size - len(sampled))))
        
        return sampled[:self.sample_size]
    
    def validate_images(self, samples: List[Dict]) -> List[Dict]:
        """验证图片可读取"""
        print("Validating images...")
        valid = []
        for s in tqdm(samples):
            try:
                img = Image.open(s["image_path"])
                img.verify()
                valid.append(s)
            except Exception as e:
                print(f"⚠️  Invalid image: {s['image_path']}")
        print(f"✅ {len(valid)}/{len(samples)} images valid")
        return valid
    
    def save_metadata(self, samples: List[Dict], filename: str = "metadata.csv"):
        """保存 metadata CSV"""
        output_path = self.output_dir / filename
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["image_path", "label", "report"])
            writer.writeheader()
            writer.writerows(samples)
        print(f"✅ Saved metadata to {output_path}")
    
    def print_statistics(self, samples: List[Dict]):
        """打印统计信息"""
        label_counts = defaultdict(int)
        for s in samples:
            label_counts[s["label"]] += 1
        
        print("\n" + "="*50)
        print("Dataset Statistics:")
        print("="*50)
        print(f"Total samples: {len(samples)}")
        print("\nLabel distribution:")
        for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
            print(f"  {label}: {count} ({count/len(samples)*100:.1f}%)")
        print("="*50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Preprocess medical imaging datasets")
    parser.add_argument("--dataset", type=str, required=True, choices=["mimic-cxr", "rsna", "chestxray14"])
    parser.add_argument("--output_dir", type=str, default="./preprocessed")
    parser.add_argument("--sample_size", type=int, default=2000)
    parser.add_argument("--validate", action="store_true", help="Validate images (slow)")
    args = parser.parse_args()
    
    random.seed(42)  # 可复现
    
    preprocessor = DatasetPreprocessor(args.dataset, args.output_dir, args.sample_size)
    samples = preprocessor.process()
    
    if args.validate:
        samples = preprocessor.validate_images(samples)
    
    preprocessor.print_statistics(samples)
    preprocessor.save_metadata(samples)
    
    print(f"\n✅ Preprocessing complete! Use this metadata file:")
    print(f"   {args.output_dir}/metadata.csv")
    print(f"\nNext step: Run build_index.py with --metadata_csv {args.output_dir}/metadata.csv")


if __name__ == "__main__":
    main()
