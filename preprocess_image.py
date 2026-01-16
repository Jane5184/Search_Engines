import numpy as np
from PIL import Image

def center_crop(img_path, crop_size=224):
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    left = (w - crop_size) // 2
    top = (h - crop_size) // 2
    right = left + crop_size
    bottom = top + crop_size
    image = image.crop((left, top, right, bottom))
    image = np.array(image).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    image = (image - mean) / std
    image = image.transpose(2, 0, 1)
    return image[None]

def resize_short_side(img_path, target_size=224, patch_size=14):
    image = Image.open(img_path).convert("RGB")
    w, h = image.size
    
    scale = target_size / min(w, h)
    new_w = int(round(w * scale / patch_size) * patch_size)
    new_h = int(round(h * scale / patch_size) * patch_size)
    
    # 确保使用 Image.LANCZOS 或 Image.BICUBIC
    image = image.resize((new_w, new_h), resample=Image.BICUBIC)
    
    # 归一化逻辑
    image = np.array(image).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    image = (image - mean) / std
    return image.transpose(2, 0, 1)[None] # (1, 3, H, W)