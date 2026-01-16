import streamlit as st
import numpy as np
import os
from PIL import Image
from dinov2_numpy import Dinov2Numpy
from preprocess_image import resize_short_side

# --- 1. 配置区 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = r"D:\AI_Gallery_Images"

# 这里是修改后的文件名
FEAT_FILE = "gallery_v2_features.npy"
NAME_FILE = "gallery_v2_names.npy"

st.set_page_config(page_title="AI 图像检索系统 v2", layout="wide")

# --- 2. 加载逻辑 ---

@st.cache_resource
def load_model():
    weights_path = os.path.join(BASE_DIR, "vit-dinov2-base.npz")
    return Dinov2Numpy(np.load(weights_path))

# 强制不使用缓存，直接读取硬盘
def load_gallery_v2():
    feat_path = os.path.join(BASE_DIR, FEAT_FILE)
    name_path = os.path.join(BASE_DIR, NAME_FILE)
    
    if not os.path.exists(feat_path) or not os.path.exists(name_path):
        return None, None
    
    feats = np.load(feat_path)
    names = np.load(name_path)
    # 终端打印确认
    print(f">>> 正在从 {FEAT_FILE} 加载数据，数量: {len(names)}")
    return feats, names

model = load_model()
gallery_feats, gallery_names = load_gallery_v2()
num_images = len(gallery_names) if gallery_names is not None else 0

# --- 3. 界面显示 ---
st.title("🔍 基于 Dinov2 的图像检索 (V2 版)")
st.info(f"📊 数据库已同步：当前共包含 **{num_images:,}** 张图片特征。")

# --- 4. 侧边栏 ---
with st.sidebar:
    st.header("检索设置")
    uploaded_file = st.file_uploader("上传查询图片", type=["jpg", "png", "jpeg"])
    top_k = st.slider("匹配结果数量", 5, 20, 10)
    
# --- 5. 核心逻辑 ---
if gallery_feats is None:
    st.error(f"❌ 找不到索引文件 {FEAT_FILE}。请检查文件名是否正确。")
else:
    if uploaded_file is not None:
        query_image = Image.open(uploaded_file)
        
        col_q, col_p = st.columns([1, 4])
        with col_q:
            st.image(query_image, caption="您的查询图", use_container_width=True)
            
        with col_p:
            with st.spinner("正在进行特征向量比对..."):
                # 预处理并分析
                temp_path = os.path.join(BASE_DIR, "temp_query.jpg")
                query_image.convert("RGB").save(temp_path)
                query_tensor = resize_short_side(temp_path)
                
                # 提取查询特征
                query_feat = model(query_tensor)[0]
                query_feat /= np.linalg.norm(query_feat)
                
                # 计算余弦相似度
                norm_gallery = gallery_feats / np.linalg.norm(gallery_feats, axis=1, keepdims=True)
                scores = np.dot(norm_gallery, query_feat)
                
                # 排序
                best_indices = np.argsort(scores)[::-1][:top_k]
                st.success(f"已为您匹配到最相似的图片。")

        # --- 6. 网格展示 ---
        st.divider()
        res_cols = st.columns(5)
        for i, idx in enumerate(best_indices):
            img_name = gallery_names[idx]
            img_path = os.path.join(IMAGE_DIR, img_name)
            
            with res_cols[i % 5]:
                if os.path.exists(img_path):
                    st.image(Image.open(img_path), 
                             caption=f"相似度: {scores[idx]:.2%}\n{img_name}", 
                             use_container_width=True)
                else:
                    st.error(f"文件丢失")
    else:
        st.write("请在左侧上传图片以开始。")