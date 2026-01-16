import os
import numpy as np
from dinov2_numpy import Dinov2Numpy
from preprocess_image import resize_short_side
from tqdm import tqdm

def main():
    # 1. 加载模型
    weights = np.load("vit-dinov2-base.npz")
    model = Dinov2Numpy(weights)
    
    image_dir = r"D:\AI_Gallery_Images"
    all_features = []
    image_names = []

    # 2. 遍历 D 盘文件夹
    files = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
    
    print("开始提取特征（这可能需要一段时间）...")
    for filename in tqdm(files):
        img_path = os.path.join(image_dir, filename)
        try:
            # 使用你实现的 resize_short_side
            img_tensor = resize_short_side(img_path, target_size=224)
            # 提取特征
            feat = model(img_tensor) # shape: (1, 768)
            all_features.append(feat[0])
            image_names.append(filename)
        except Exception as e:
            print(f"跳过损坏图片 {filename}: {e}")

    # 3. 保存结果到本地
    # 以后检索时，只需要加载这两个文件，不需要重新跑模型
    np.save("gallery_features.npy", np.array(all_features))
    np.save("gallery_names.npy", np.array(image_names))
    print("特征库构建完成！")

if __name__ == "__main__":
    main()