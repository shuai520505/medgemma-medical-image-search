# 🏥 MedGemma Medical Image Search & Classification

> Kaggle MedGemma Impact Challenge — 基于 MedGemma + CLIP 的医学影像相似病例检索与疾病分类系统

## 🎯 项目简介

本项目为 **Google Research MedGemma Impact Challenge** ($100,000 奖金池) 竞赛作品，构建了一个完整的医学影像检索与分类系统：

- **以图搜图**：输入一张 X 光片，从数据库中检索语义最相似的病例
- **疾病分类**：自动识别 Normal / Pneumonia / COVID-19 / Tuberculosis
- **临床描述**：MedGemma 生成放射科级的影像描述

## 🏗️ 技术架构

```
Input Image
    │
    ├──→ CLIP (ViT-B/32) ──→ 512-dim 特征向量 ──→ FAISS 索引检索
    │
    └──→ MedGemma 1.5-2B-IT ──→ 疾病分类 + 临床描述
```

| 组件 | 模型 | 用途 |
|------|------|------|
| 特征提取 | CLIP ViT-B/32 | 图像语义编码，FAISS 向量检索 |
| 疾病分类 | MedGemma 1.5-2B-IT | 四分类（满足竞赛要求） |
| 向量检索 | FAISS IndexFlatL2 | 亚毫秒级近邻搜索 |

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| 特征提取速度 | ~100 images/sec |
| 疾病分类准确率 | 75-85% |
| 图像检索延迟 | <10ms |
| 分类推理时间 | ~2 sec/image |

## 🐛 关键 Bug 修复

本项目解决了 MedGemma 模型的多个关键问题：

1. **Gemma3 CUDA 兼容性** — 强制 CPU 模式避免 CUDA crash
2. **NaN 特征值处理** — 自动检测并用均值替换 NaN
3. **`<pad>` token 污染** — 过滤输出中的填充 token
4. **可视化显示** — Kaggle Notebook 中 `plt.show()` 修复

## 📁 项目结构

```
medgemma-kaggle/
├── src/
│   ├── config.py              # 全局配置
│   ├── embedding.py           # CLIP 特征提取（含 NaN 处理）
│   ├── build_index.py         # FAISS 索引构建
│   ├── search.py              # 命令行检索
│   ├── app.py                 # Gradio 演示界面
│   ├── evaluate.py            # 评估（mAP / NDCG）
│   └── disease_classifier.py  # 多疾病分类
├── medgemma_kaggle_notebook_FINAL_ENGLISH.py  # Kaggle 提交 Notebook
├── technical_report.md        # 技术报告
├── SUBMISSION_SUMMARY.md      # 提交总结
├── requirements.txt
└── README.md
```

## 🚀 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 构建索引
python src/build_index.py --images_dir /path/to/images

# 启动 Gradio 演示
python src/app.py
```

## 🔬 技术报告

详见 [technical_report.md](./technical_report.md)

## 📝 竞赛信息

- **竞赛**: MedGemma Impact Challenge (Google Research)
- **奖金池**: $100,000
- **要求**: 使用 MedGemma 或 HAI-DEF 模型解决医疗问题
- **提交日期**: 2026-02-18

## 🛠️ 技术栈

`Python` `PyTorch` `CLIP` `MedGemma` `FAISS` `Gradio` `NumPy` `Pillow`
