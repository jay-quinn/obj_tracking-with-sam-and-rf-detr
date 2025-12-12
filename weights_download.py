import os
import requests
import logging

# 1. 设置简单的日志打印，方便看进度
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 2. 定义下载链接 (直接复用你提供的字典)
HOSTED_MODELS = {
    "rf-detr-base.pth": "https://storage.googleapis.com/rfdetr/rf-detr-base-coco.pth",
    "rf-detr-base-o365.pth": "https://storage.googleapis.com/rfdetr/top-secret-1234/lwdetr_dinov2_small_o365_checkpoint.pth",
    "rf-detr-base-2.pth": "https://storage.googleapis.com/rfdetr/rf-detr-base-2.pth",
    "rf-detr-large.pth": "https://storage.googleapis.com/rfdetr/rf-detr-large.pth",
    "rf-detr-nano.pth": "https://storage.googleapis.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
    "rf-detr-small.pth": "https://storage.googleapis.com/rfdetr/small_coco/checkpoint_best_regular.pth",
    "rf-detr-medium.pth": "https://storage.googleapis.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
    "rf-detr-seg-preview.pt": "https://storage.googleapis.com/rfdetr/rf-detr-seg-preview.pt",
}

# 3. 补充缺失的 download_file 辅助函数
def download_file(url, filename):
    """
    流式下载文件并显示简单进度
    """
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status() # 检查请求是否成功
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filename, 'wb') as f:
            if total_size == 0:
                f.write(response.content)
            else:
                dl = 0
                for data in response.iter_content(chunk_size=4096):
                    dl += len(data)
                    f.write(data)
                    # 打印进度 (每下载 5MB 打印一次，避免刷屏)
                    if dl % (5 * 1024 * 1024) < 4096: 
                        done = int(50 * dl / total_size)
                        print(f"\rDownloading {filename}: [{'=' * done}{' ' * (50-done)}] {dl/1024/1024:.2f} MB", end='', flush=True)
        print(f"\nSaved to: {os.path.abspath(filename)}")
        
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")

# 4. 你的原始函数逻辑 (稍作修改以适配环境)
def download_pretrain_weights(pretrain_weights: str, redownload=False):
    # 检查输入的 key 是否在字典里
    if pretrain_weights in HOSTED_MODELS:
        if redownload or not os.path.exists(pretrain_weights):
            logger.info(f"Start downloading pretrained weights for: {pretrain_weights}")
            download_file(
                HOSTED_MODELS[pretrain_weights],
                pretrain_weights,
            )
        else:
            logger.info(f"File {pretrain_weights} already exists. Skipping.")
    else:
        logger.error(f"Model key '{pretrain_weights}' not found in HOSTED_MODELS.")
        logger.info(f"Available keys: {list(HOSTED_MODELS.keys())}")

# ==========================================
# 5. 主程序入口：在这里修改你想下载的模型
# ==========================================
if __name__ == "__main__":
    
    # 选项 A: 下载最常用的 Base 模型
    print("--- Downloading nano Model ---")
    download_pretrain_weights("rf-detr-nano.pth")

    # 选项 B: 下载所有模型 (如果你网速快，想一次性下完)
    # for model_key in HOSTED_MODELS.keys():
    #     download_pretrain_weights(model_key)