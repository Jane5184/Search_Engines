import os
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

def download_single_image(url, save_path):
    if os.path.exists(save_path):
        return
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10, stream=True)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
    except:
        pass

def main():
    csv_path = "data.csv"
    save_dir = r"D:\AI_Gallery_Images"
    # 既然缺 3000 多张，我们再读 6000 行以保证能凑齐
    start_row = 10100 
    fetch_rows = 6000 
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    print(f"正在从第 {start_row} 行开始读取...")
    df = pd.read_csv(csv_path, header=None, skiprows=start_row, nrows=fetch_rows)
    urls = df[0].tolist()

    with ThreadPoolExecutor(max_workers=30) as executor:
        futures = []
        for i, url in enumerate(urls):
            # 命名从 10100 开始往后排
            save_path = os.path.join(save_dir, f"{i + start_row:05d}.jpg")
            futures.append(executor.submit(download_single_image, str(url).strip(), save_path))
        
        for _ in tqdm(futures, total=len(urls), desc="补全下载进度"):
            _.result()

    final_count = len([f for f in os.listdir(save_dir) if f.endswith('.jpg')])
    print(f"下载结束，当前 D 盘总图片数: {final_count}")

if __name__ == "__main__":
    main()


    