import numpy as np

from dinov2_numpy import Dinov2Numpy
from preprocess_image import center_crop

def main():
    print("Loading weights...")
    try:
        weights = np.load("vit-dinov2-base.npz")
    except FileNotFoundError:
        print("Error: 'vit-dinov2-base.npz' not found. Please ensure the weights file is in the current directory.")
        return

    vit = Dinov2Numpy(weights)

    print("Processing cat image...")
    try:
        cat_pixel_values = center_crop("./demo_data/cat.jpg")
        cat_feat = vit(cat_pixel_values)
        print(f"Cat feature shape: {cat_feat.shape}")
    except Exception as e:
        print(f"Error processing cat.jpg: {e}")

    print("Processing dog image...")
    try:
        dog_pixel_values = center_crop("./demo_data/dog.jpg")
        dog_feat = vit(dog_pixel_values)
        print(f"Dog feature shape: {dog_feat.shape}")
    except Exception as e:
        print(f"Error processing dog.jpg: {e}")
        
    # 可选：加载官方提供的特征进行对比（如果 demo_data 里有的话）
    try:
        ref_feat = np.load("./demo_data/cat_dog_feature.npy")
        # 假设 ref_feat[0] 是 cat, ref_feat[1] 是 dog
        diff_cat = np.mean(np.abs(cat_feat - ref_feat[0]))
        diff_dog = np.mean(np.abs(dog_feat - ref_feat[1]))
        print(f"\nDifference with reference (Cat): {diff_cat:.6f}")
        print(f"Difference with reference (Dog): {diff_dog:.6f}")
        if diff_cat < 1e-4 and diff_dog < 1e-4:
            print("SUCCESS: Implementation matches reference!")
        else:
            print("WARNING: Difference is too large. Check implementation.")
    except FileNotFoundError:
        print("\nReference feature file not found, skipping comparison.")

if __name__ == "__main__":
    main()