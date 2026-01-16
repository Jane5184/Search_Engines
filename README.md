这是一个为您整理的 `README.md` 文件，完整体现了您代码的功能、系统架构以及运行流程。

---

# DINOv2 Image Retrieval System (NumPy Implementation)

本项目实现了一个基于 **DINOv2** 视觉大模型的图像检索系统。核心推理完全脱离深度学习框架，仅使用 **NumPy** 实现，并集成了图像下载、特征提取、以及基于 **Streamlit** 的 Web 交互界面。

## 🚀 功能特性

* **纯 NumPy 推理**：手工实现了 Vision Transformer (ViT) 的全部逻辑，包括多头注意力机制（MHA）、位置编码插值（Bicubic）和 LayerScale。
* **高精度还原**：经过 `debug.py` 验证，NumPy 实现版本与 PyTorch 官方预训练模型的特征输出误差为 。
* **万级数据处理**：支持从 CSV 链接大规模并发下载图片，并能高效提取与存储万级规模的图像特征库。
* **交互式检索**：提供友好的 Web 界面，支持用户上传图片并实时返回相似度最高的 Top-K 结果。

---

## 📂 模块说明

| 文件名 | 功能描述 |
| --- | --- |
| `dinov2_numpy.py` | **核心模型**：实现 ViT 架构、Transformer Block 及位置编码插值。 |
| `preprocess_image.py` | **预处理**：实现图像缩放（Bicubic）、中心裁剪及归一化逻辑。 |
| `extract_gallery_features.py` | **特征提取**：遍历 D 盘图片文件夹，生成高维特征向量索引。 |
| `app.py` | **Web 前端**：基于 Streamlit 构建，处理图片上传、特征比对与结果展示。 |
| `download_images.py` | **数据采集**：使用线程池并发从 CSV URL 下载图片至本地。 |
| `debug.py` | **精度校验**：对比 NumPy 输出与官方参考特征，确保算法实现准确。 |

---

## 🛠️ 环境要求

* Python 3.10+
* 依赖库：
```bash
pip install numpy pillow scipy pandas requests tqdm streamlit

```



---

## 📖 使用指南

### 1. 准备权重

确保项目根目录下存在 DINOv2 的权重文件：`vit-dinov2-base.npz`。

### 2. 图像下载与校验

运行以下命令下载图片库并验证模型精度：

```bash
python download_images.py  # 从 CSV 下载图片到 D:\AI_Gallery_Images
python debug.py            # 验证模型推理精度

```

### 3. 构建特征索引库

提取本地图片的特征并保存为 `v2` 版本的 `.npy` 文件：

```bash
python extract_gallery_features.py  # 提取 10,088 张图片特征

```

> **注意**：如果更新了图片库，务必重新运行此脚本以更新索引。

### 4. 启动检索网页

使用 Streamlit 开启 Web 界面：

```bash
streamlit run app.py

```

---

## 📊 实验表现

* **模型规模**：ViT-Base (768 维特征向量)。
* **数据库容量**：已验证支持 10,088 张图像检索。
* **匹配精度**：余弦相似度计算，Top-1 匹配准确率极高。

## 📝 备注

本项目为学术/学习用途，展示了如何在不依赖复杂深度学习框架的情况下，利用矩阵运算实现先进的视觉特征提取与检索技术。# Search_Engines
