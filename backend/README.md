# 医院 RAG 知识库系统

基于 **LangChain + LangServe** 的完整 RAG（检索增强生成）系统，自动追踪文档来源。

## 特性

✅ **自动来源追踪**：回答中自动标注引用的文档，显示文件名、页码、相似度分数  
✅ **对外 API 接口**：基于 FastAPI + LangServe，自动生成 Swagger 文档  
✅ **交互式 Playground**：LangServe 自带的可视化测试界面  
✅ **多格式支持**：PDF、Word、TXT 文档  
✅ **中文优化**：使用多语言 Embedding 模型，支持中文语义检索  

## 技术栈

- **LangChain**: RAG 框架，原生支持来源追踪
- **LangServe**: 一行代码暴露 API，自动生成文档和 Playground
- **ChromaDB**: 轻量级向量数据库
- **FastAPI**: 高性能 Web 框架
- **Sentence Transformers**: 多语言 Embedding 模型

## 快速开始

### 1. 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 配置环境变量

复制 `.env.example` 为 `.env`，并填写你的 API Key：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
OPENAI_API_KEY=sk-your-openai-key
```

**支持的 LLM 选项：**
- OpenAI GPT-3.5/4
- 智谱 AI（需修改代码中的 LLM 初始化）
- 通义千问（需修改代码中的 LLM 初始化）

### 3. 准备文档

将你的文档放入 `data/documents/` 目录：

```bash
data/documents/
├── 探视管理制度.pdf
├── 住院须知.docx
└── 医院规章制度.txt
```

支持的格式：`.pdf`, `.docx`, `.txt`

### 4. 初始化 RAG 系统

运行初始化脚本，自动完成文档加载、切分、向量化：

```bash
python init_rag.py
```

这个过程会：
1. 加载所有文档
2. 智能切分为小块（chunk_size=500，overlap=50）
3. 使用 Embedding 模型向量化
4. 创建 ChromaDB 向量数据库
5. 初始化 RAG 链

### 5. 启动 API 服务

```bash
python main.py
```

服务启动后，访问：
- **Swagger 文档**: http://localhost:8000/api/docs
- **LangServe Playground**: http://localhost:8000/rag/playground
- **ReDoc 文档**: http://localhost:8000/api/redoc

## API 使用

### 认证

所有 API 请求需要在 Header 中携带 API Key：

```bash
X-API-Key: sk_hospital_rag_dev_123456
```

### 查询知识库

**请求：**

```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: sk_hospital_rag_dev_123456" \
  -d '{
    "question": "医院的探视时间是什么？",
    "top_k": 5
  }'
```

**响应（自动包含来源文档）：**

```json
{
  "answer": "根据医院探视管理制度[文档1]，探视时间为每天14:00-17:00...",
  "source_documents": [
    {
      "rank": 1,
      "file_name": "探视管理制度.pdf",
      "page": 3,
      "similarity_score": 0.9234,
      "content_preview": "第三条 探视时间规定：住院患者探视时间为每天下午14:00至17:00...",
      "content": "完整的文档内容..."
    },
    {
      "rank": 2,
      "file_name": "住院须知.docx",
      "similarity_score": 0.8567,
      "content_preview": "..."
    }
  ],
  "query_info": {
    "original_query": "医院的探视时间是什么？",
    "top_k": 5
  }
}
```

### 上传新文档

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -H "X-API-Key: sk_hospital_rag_dev_123456" \
  -F "file=@新文档.pdf"
```

### 列出所有文档

```bash
curl -X GET "http://localhost:8000/api/documents/list" \
  -H "X-API-Key: sk_hospital_rag_dev_123456"
```

## LangServe Playground

访问 http://localhost:8000/rag/playground 可以使用交互式界面测试 RAG 系统：

1. 在输入框中输入问题
2. 点击 "Invoke" 执行查询
3. 查看返回的回答和来源文档
4. 支持流式输出（Stream）和批量查询（Batch）

## 本地测试

### 交互式查询

```bash
python test_query.py
```

这会启动一个命令行交互界面，可以直接输入问题测试 RAG 系统。

## 项目结构

```
backend/
├── app/
│   ├── core/
│   │   └── config.py          # 配置管理
│   ├── services/
│   │   ├── document_processor.py  # 文档处理
│   │   ├── vector_store.py        # 向量数据库
│   │   └── rag_chain.py           # RAG 链（带来源追踪）
│   └── api/
├── data/
│   ├── documents/             # 原始文档
│   └── vectordb/              # 向量数据库
├── main.py                    # FastAPI 主应用
├── init_rag.py                # 初始化脚本
├── test_query.py              # 测试脚本
├── requirements.txt           # 依赖
└── .env                       # 环境变量
```

## 配置说明

在 `.env` 文件中可以调整以下参数：

```env
# 文档切分参数
CHUNK_SIZE=500          # 每个文档块的大小
CHUNK_OVERLAP=50        # 块之间的重叠字符数

# 检索参数
TOP_K=5                 # 检索返回的文档数量
TEMPERATURE=0.7         # LLM 生成温度（0-1）

# Embedding 模型
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

## 来源追踪原理

系统使用 LangChain 的 `RetrievalQA` 链，通过 `return_source_documents=True` 参数自动追踪来源：

1. **检索阶段**：向量数据库返回 Top-K 相似文档及其元数据
2. **生成阶段**：LLM 基于检索到的文档生成回答，Prompt 要求标注来源
3. **返回阶段**：自动返回回答 + 来源文档列表（包含文件名、页码、相似度）

## 常见问题

### Q: 如何使用国内大模型？

修改 `app/services/rag_chain.py` 中的 `_init_llm` 方法：

```python
# 使用智谱 AI
from langchain.chat_models import ChatZhipuAI
llm = ChatZhipuAI(api_key=settings.zhipuai_api_key)

# 使用通义千问
from langchain.chat_models import ChatTongyi
llm = ChatTongyi(api_key=settings.dashscope_api_key)
```

### Q: 如何提高检索准确率？

1. 调整 `CHUNK_SIZE` 和 `CHUNK_OVERLAP`
2. 增加 `TOP_K` 值
3. 使用更好的 Embedding 模型（如 OpenAI 的 text-embedding-ada-002）
4. 添加重排序（Reranker）

### Q: 如何部署到生产环境？

```bash
# 使用 Gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000

# 或使用 Docker
docker build -t hospital-rag .
docker run -p 8000:8000 hospital-rag
```

## 许可证

MIT License
