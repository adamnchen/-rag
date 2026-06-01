# Backend Scripts 目录说明

本目录包含了医院RAG系统的所有辅助脚本，按功能分类组织。

## 目录结构

### 📁 build/ - 构建脚本
用于构建和初始化向量数据库的脚本。

- `init_rag.py` - RAG系统初始化脚本
- `build_vectordb_bge.py` - 使用BGE模型构建向量数据库
- `build_vectordb_bge_fast.py` - 快速构建BGE向量数据库
- `build_vectorstore_from_partial_structured.py` - 从部分结构化数据构建向量库
- `run_structured_chunk_once.py` - 运行一次结构化分块
- `run_structured_full_pipeline.py` - 运行完整的结构化处理流程

### 📁 tests/ - 测试脚本
用于测试系统各个功能模块的脚本。

- `test_query.py` - 测试基本查询功能
- `test_medical_query.py` - 测试医疗查询功能
- `test_full_flow.py` - 测试完整流程
- `test_separate_retrieval.py` - 测试分离检索功能
- `test_structured_retrieval.py` - 测试结构化检索功能
- `example_api_call.py` - API调用示例

### 📁 checks/ - 检查脚本
用于检查系统状态、数据质量和验证的脚本。

- `check_vectordb.py` - 检查向量数据库内容
- `check_status.py` - 检查系统状态
- `check_disease.py` - 检查疾病数据
- `check_xray_items.py` - 检查X光检查项目
- `quick_check.py` - 快速检查
- `view_raw_chunks.py` - 查看原始文本块
- `evaluate_chunks.py` - 评估文本块质量

### 📁 data_processing/ - 数据处理脚本
用于添加、提取和处理医疗数据的脚本。

- `add_items_simple.py` - 简单添加项目
- `add_manual_samples_to_vectordb.py` - 手动添加样本到向量数据库
- `add_medical_items_to_vectordb.py` - 添加医疗项目到向量数据库
- `extract_medical_items.py` - 提取医疗项目
- `verify_medical_items.py` - 验证医疗项目
- `search_chest_xray.py` - 搜索胸部X光相关内容

### 📁 tools/ - 工具脚本
通用工具和辅助功能脚本。

- `download_bge_model.py` - 下载BGE模型（HuggingFace）
- `download_bge_modelscope.py` - 下载BGE模型（ModelScope）
- `convert_doc_to_docx.py` - 转换DOC文件为DOCX格式

## 使用说明

### 首次使用

1. 下载模型：
```bash
python scripts/tools/download_bge_model.py
```

2. 初始化RAG系统：
```bash
python scripts/build/init_rag.py
```

3. 测试系统：
```bash
python scripts/tests/test_query.py
```

### 日常使用

- 构建向量数据库：使用 `scripts/build/` 下的脚本
- 测试功能：使用 `scripts/tests/` 下的脚本
- 检查数据：使用 `scripts/checks/` 下的脚本
- 处理数据：使用 `scripts/data_processing/` 下的脚本

## 注意事项

- 所有脚本都应该从backend根目录运行
- 确保已经正确配置 `.env` 文件
- 运行脚本前请确保已安装所有依赖：`pip install -r requirements.txt`
