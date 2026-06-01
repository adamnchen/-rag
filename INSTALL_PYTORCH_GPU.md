# 医院RAG系统 - PyTorch GPU版本安装指南

## 问题诊断

当前安装的是 PyTorch CPU版本（2.12.0+cpu），无法使用GPU加速。

## 解决方案

### 1. 卸载当前的CPU版本

```bash
pip uninstall torch torchvision torchaudio
```

### 2. 安装GPU版本（CUDA 11.8）

根据你的CUDA 13.1版本，推荐安装CUDA 11.8版本的PyTorch（向下兼容）：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

或者使用CUDA 12.1版本：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. 验证安装

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

预期输出：
```
PyTorch: 2.x.x+cu118
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

## 安装完成后

重新运行向量库构建脚本：

```bash
python build_vectordb_bge.py
```

## 注意事项

- 安装过程可能需要下载约2GB的文件
- 确保网络连接稳定
- 如果下载速度慢，可以使用国内镜像源
