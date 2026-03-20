"""
MedGemma 特征提取优化版本
- 仅加载视觉编码器（不要语言模型部分）
- 支持批量处理
- 显存优化
"""
import os
from typing import List
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel


def load_vision_encoder(model_id: str, use_fp16: bool = True, use_8bit: bool = False):
    """
    加载 MedGemma 视觉编码器（不加载语言模型部分）
    
    Args:
        model_id: 模型 ID（如 google/medgemma-1.5-4b-it）
        use_fp16: 是否使用 fp16（节省显存）
        use_8bit: 是否使用 8bit 量化（需安装 bitsandbytes）
    """
    dtype = torch.float16 if use_fp16 and torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载完整模型
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=dtype,
        load_in_8bit=use_8bit,
        trust_remote_code=True
    )
    
    # 提取视觉编码器（节省显存）
    if hasattr(model, "vision_model"):
        vision_model = model.vision_model
    elif hasattr(model, "vision_tower"):
        vision_model = model.vision_tower
    else:
        vision_model = model  # 如果没有分离，用完整模型
    
    vision_model.to(device)
    vision_model.eval()
    
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    
    return vision_model, processor, device


def extract_features_batch(
    vision_model,
    processor,
    image_paths: List[str],
    device: str,
    batch_size: int = 8
) -> np.ndarray:
    """
    批量提取图片特征
    
    Returns:
        np.ndarray: [N, feature_dim] 归一化特征向量
    """
    all_features = []
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        
        # 读取图片
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        
        # 预处理
        inputs = processor(images=images, return_tensors="pt")
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(device)
        else:
            inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # 提取特征
        with torch.no_grad():
            outputs = vision_model(**inputs)
            # 尝试多种特征提取方式
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                features = outputs.pooler_output
            elif hasattr(outputs, "last_hidden_state"):
                features = outputs.last_hidden_state[:, 0]  # CLS token
            else:
                features = outputs[0][:, 0]
        
        # L2 归一化（用于余弦相似度）
        features = torch.nn.functional.normalize(features, dim=-1)
        all_features.append(features.cpu().numpy())
    
    return np.concatenate(all_features, axis=0)


def extract_single_feature(
    vision_model,
    processor,
    image_path: str,
    device: str
) -> np.ndarray:
    """
    提取单张图片特征（用于实时检索）
    
    Returns:
        np.ndarray: [1, feature_dim]
    """
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=[image], return_tensors="pt")
    
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(device)
    else:
        inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = vision_model(**inputs)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            features = outputs.pooler_output
        elif hasattr(outputs, "last_hidden_state"):
            features = outputs.last_hidden_state[:, 0]
        else:
            features = outputs[0][:, 0]
    
    features = torch.nn.functional.normalize(features, dim=-1)
    return features.cpu().numpy()


# ========== 使用示例 ==========
if __name__ == "__main__":
    # 1. 加载模型（只加载视觉编码器）
    vision_model, processor, device = load_vision_encoder(
        model_id="google/medgemma-1.5-4b-it",
        use_fp16=True,
        use_8bit=False  # 如需进一步节省显存，改为 True
    )
    
    # 2. 批量提取特征（用于构建索引）
    image_paths = [
        "/kaggle/input/dataset/image1.jpg",
        "/kaggle/input/dataset/image2.jpg",
        # ...
    ]
    features = extract_features_batch(
        vision_model, processor, image_paths, device, batch_size=4
    )
    print(f"提取特征形状: {features.shape}")  # [N, 1536] 或其他维度
    
    # 3. 单张图片提取（用于实时检索）
    query_feature = extract_single_feature(
        vision_model, processor, "/path/to/query.jpg", device
    )
    print(f"查询特征形状: {query_feature.shape}")  # [1, 1536]
