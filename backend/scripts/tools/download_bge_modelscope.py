"""从ModelScope下载BGE模型（国内最稳定）"""
import os

print("从 ModelScope（魔搭社区）下载 BGE-Large-ZH-v1.5 模型")
print("="*60)

try:
    from modelscope import snapshot_download
    
    print("开始下载模型...")
    model_dir = snapshot_download(
        'AI-ModelScope/bge-large-zh-v1.5',
        cache_dir='./models'
    )
    
    print("\n" + "="*60)
    print(f"[OK] 模型下载完成！")
    print(f"模型路径: {model_dir}")
    print("="*60)
    print("\n下一步：修改配置文件使用本地模型路径")
    
except ImportError:
    print("[ERROR] 未安装 modelscope 库")
    print("\n请先安装:")
    print("pip install modelscope")
    
except Exception as e:
    print(f"\n[ERROR] 下载失败: {e}")
