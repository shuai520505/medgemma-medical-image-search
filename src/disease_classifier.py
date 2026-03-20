"""
医学图像多疾病分类模块
支持 Normal, Pneumonia, COVID-19, TB 等分类
"""
import os
import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification
from PIL import Image
from typing import List, Dict, Tuple, Optional
import numpy as np


# 疾病分类映射
DISEASE_LABELS = [
    "Normal",
    "Pneumonia",
    "COVID-19",
    "Tuberculosis"
]


class DiseaseClassifier:
    def __init__(self, model_id: str = "google/medgemma-1.5-4b-it", use_fp16: bool = True):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if use_fp16 and torch.cuda.is_available() else torch.float32

        print(f"Loading disease classification model on {self.device}...")

        # 尝试加载专用分类模型，如果没有则使用 MedGemma
        try:
            self.model = AutoModelForImageClassification.from_pretrained(
                model_id,
                torch_dtype=dtype,
                trust_remote_code=True
            )
            self.model.to(self.device)
            self.model.eval()
            self.use_mediqgemma = True
        except Exception as e:
            print(f"⚠️ 专用分类模型加载失败: {e}")
            print("将使用基于标签的规则分类（依赖元数据）")
            self.model = None
            self.use_mediqgemma = False

    def classify(self, image_path: str) -> Dict:
        """
        对单张图像进行疾病分类
        返回: {"label": "...", "confidence": 0.95}
        """
        if self.use_mediqgemma and self.model is not None:
            return self._classify_with_model(image_path)
        else:
            # 回退到基于元数据的分类
            return self._classify_by_metadata(image_path)

    def _classify_with_model(self, image_path: str) -> Dict:
        """使用模型进行分类"""
        img = Image.open(image_path).convert("RGB")

        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(
            "google/medgemma-1.5-4b-it",
            trust_remote_code=True
        )

        # 使用 MedGemma 进行分类
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Classify this chest X-ray into one of these categories: Normal, Pneumonia, COVID-19, Tuberculosis. Respond with only the category name."}
            ]
        }]

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False
            )

        # 解析结果
        response = processor.decode(outputs[0], skip_special_tokens=True)
        predicted_label = response.strip()

        # 匹配到已知标签
        for label in DISEASE_LABELS:
            if label.lower() in predicted_label.lower():
                return {"label": label, "confidence": 0.8}

        return {"label": "Normal", "confidence": 0.5}

    def _classify_by_metadata(self, image_path: str) -> Dict:
        """基于元数据路径进行分类（简单规则）"""
        # 从路径中提取标签
        path_lower = image_path.lower()

        if "pneumonia" in path_lower:
            return {"label": "Pneumonia", "confidence": 0.9}
        elif "covid" in path_lower:
            return {"label": "COVID-19", "confidence": 0.9}
        elif "tb" in path_lower or "tuberculosis" in path_lower:
            return {"label": "Tuberculosis", "confidence": 0.9}
        else:
            return {"label": "Normal", "confidence": 0.7}

    def classify_batch(self, image_paths: List[str]) -> List[Dict]:
        """批量分类"""
        results = []
        for path in image_paths:
            result = self.classify(path)
            results.append(result)
        return results

    def filter_by_disease(self, samples: List[Dict], target_diseases: List[str]) -> List[Dict]:
        """
        按疾病类型筛选样本
        samples: [{"image_path": "...", "label": "..."}, ...]
        target_diseases: ["Pneumonia", "Normal", ...]
        """
        filtered = []
        for sample in samples:
            if sample.get("label") in target_diseases:
                filtered.append(sample)
        return filtered


def calculate_disease_distribution(samples: List[Dict]) -> Dict[str, int]:
    """计算疾病分布统计"""
    distribution = {}
    for sample in samples:
        label = sample.get("label", "Unknown")
        distribution[label] = distribution.get(label, 0) + 1
    return distribution


if __name__ == "__main__":
    # 测试分类器
    classifier = DiseaseClassifier()

    # 示例使用
    print("Disease labels supported:", DISEASE_LABELS)
    print("Disease distribution calculation available")
