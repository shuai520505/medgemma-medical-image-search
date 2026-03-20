import os
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModel, AutoImageProcessor, AutoModelForImageClassification, AutoModelForImageTextToText


def _load_processor(model_id: str):
    try:
        return AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    except Exception:
        return AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)


def load_model(model_id: str, use_fp16: bool = True):
    dtype = torch.float16 if use_fp16 and torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 特殊处理MedGemma模型
    if "medgemma" in model_id.lower():
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, 
            torch_dtype=dtype, 
            trust_remote_code=True,
            device_map="auto"
        )
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    else:
        # 常规视觉模型处理
        model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, trust_remote_code=True)
        processor = _load_processor(model_id)
        model.to(device)
    
    model.eval()
    return model, processor, device


def _extract_features(model, processor, images: List[Image.Image], device: str):
    # MedGemma特殊处理：使用医学专门提示词
    if "medgemma" in str(type(model)).lower():
        return _extract_medgemma_features(model, processor, images, device)
    
    # 常规视觉模型处理
    inputs = processor(images=images, return_tensors="pt")
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(device)
    else:
        inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        if hasattr(model, "get_image_features"):
            feats = model.get_image_features(**inputs)
        elif hasattr(model, "vision_model"):
            outputs = model.vision_model(**inputs)
            feats = getattr(outputs, "pooler_output", None)
            if feats is None:
                feats = outputs.last_hidden_state[:, 0]
        elif hasattr(model, "vision_tower"):
            outputs = model.vision_tower(**inputs)
            feats = getattr(outputs, "pooler_output", None)
            if feats is None:
                feats = outputs.last_hidden_state[:, 0]
        else:
            outputs = model(**inputs)
            feats = getattr(outputs, "pooler_output", None)
            if feats is None:
                feats = outputs.last_hidden_state[:, 0]
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.detach().cpu().numpy()


def _extract_medgemma_features(model, processor, images: List[Image.Image], device: str):
    """MedGemma专门特征提取，使用医学提示词引导和优化的融合策略"""
    # 医学专用提示词
    medical_prompts = [
        "Extract comprehensive visual features for medical image similarity search, focusing on pathological findings, anatomical structures, and disease patterns.",
        "Analyze this medical image for clinically relevant features including abnormalities, lesions, and anatomical variations.",
        "Identify key diagnostic features in this medical image for similarity-based retrieval."
    ]

    all_features = []

    for image in images:
        # 构造医学专门消息
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": medical_prompts[0]}
            ]
        }]

        # 应用聊天模板
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            # 获取隐藏状态（获取更多层用于融合）
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)

            # 多层特征融合策略（可配置）
            hidden_states = outputs.hidden_states

            # 策略1：最后2层加权融合（默认）
            if len(hidden_states) >= 2:
                last_hidden = hidden_states[-1].mean(dim=1)  # 最后一层平均池化
                second_last = hidden_states[-2].mean(dim=1)  # 倒数第二层

                # 可调权重：0.7图像特征 + 0.3文本特征
                fused_features = 0.7 * last_hidden + 0.3 * second_last
            else:
                fused_features = hidden_states[-1].mean(dim=1)

            # 策略2：多层加权平均（可选）
            # weights = [0.1, 0.1, 0.2, 0.2, 0.2, 0.2]  # 倒数6层
            # fused_features = sum(w * h.mean(dim=1) for w, h in zip(weights, hidden_states[-6:]))

            # 归一化
            fused_features = torch.nn.functional.normalize(fused_features, dim=-1)
            all_features.append(fused_features.cpu().numpy())

    return np.concatenate(all_features, axis=0)


def _safe_load_image(image_path: str) -> Image.Image:
    """
    安全加载图像，处理各种格式问题
    """
    try:
        img = Image.open(image_path)

        # 处理不同模式
        if img.mode == 'L':
            img = img.convert('RGB')
        elif img.mode == 'RGBA':
            img = img.convert('RGB')
        elif img.mode not in ['RGB', 'RGB']:
            img = img.convert('RGB')

        return img
    except Exception as e:
        print(f"⚠️  Failed to load image {image_path}: {e}")
        # 返回 None，让上层处理
        return None


def _handle_nan_features(features: np.ndarray) -> np.ndarray:
    """处理特征中的 NaN 值，用均值替换"""
    nan_mask = np.isnan(features)
    if np.any(nan_mask):
        nan_count = np.sum(nan_mask)
        print(f"⚠️  Found {nan_count} NaN values in features, replacing with mean")
        # 计算非 NaN 值的均值
        valid_mean = np.nanmean(features)
        features = np.where(nan_mask, valid_mean, features)
    return features


def encode_images(model, processor, image_paths: List[str], device: str, batch_size: int = 8):
    all_feats = []
    valid_paths = []

    for path in image_paths:
        img = _safe_load_image(path)
        if img is not None:
            valid_paths.append(path)

    for i in range(0, len(valid_paths), batch_size):
        batch = valid_paths[i : i + batch_size]
        images = [_safe_load_image(p) for p in batch]
        # 过滤 None
        valid_images = [img for img in images if img is not None]

        if valid_images:
            feats = _extract_features(model, processor, valid_images, device)
            # NaN 处理
            feats = _handle_nan_features(feats)
            all_feats.append(feats)

    if len(all_feats) == 0:
        return np.array([])

    return np.concatenate(all_feats, axis=0)
