"""手动下载BGE模型的脚本"""
import os
from huggingface_hub import snapshot_download

# 设置使用国内镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

print("开始下载 BGE-Large-ZH-v1.5 模型...")
print("使用镜像源: https://hf-mirror.com")
print("这可能需要几分钟时间，请耐心等待...")
print("="*60)

try:
    # 下载模型到本地
    model_path = snapshot_download(
        repo_id="BAAI/bge-large-zh-v1.5",
        cache_dir="./models",
        resume_download=True,
        local_files_only=False,
    )
    
    print("\n" + "="*60)
    print(f"[OK] 模型下载完成！")
    print(f"模型路径: {model_path}")
    print("="*60)
    
except Exception as e:
    print(f"\n[ERROR] 下载失败: {e}")
    print("\n备选方案:")
    print("1. 检查网络连接")
    print("2. 或者使用现有模型 + 优化检索策略")
