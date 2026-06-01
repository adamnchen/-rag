import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings


BACKEND_DIR = Path(__file__).resolve().parents[2]


def _resolve_backend_relative_path(value: str) -> str:
    """Resolve local relative paths from the backend directory, not the shell cwd."""
    path = Path(value)
    if path.is_absolute():
        return str(path)

    normalized = value.replace("\\", "/")
    if normalized.startswith("./") or normalized.startswith("../"):
        return str((BACKEND_DIR / path).resolve())

    return value


def _resolve_chroma_path(value: str) -> str:
    """Keep Chroma path relative to avoid Windows HNSW unicode absolute path issues."""
    path = Path(value)
    if path.is_absolute():
        absolute_path = path
    else:
        normalized = value.replace("\\", "/")
        if normalized.startswith("./") or normalized.startswith("../"):
            absolute_path = (BACKEND_DIR / path).resolve()
        else:
            return value

    return os.path.relpath(absolute_path, Path.cwd())


class Settings(BaseSettings):
    # LLM 配置
    openai_api_key: Optional[str] = None
    openai_api_base: str = "https://api.openai.com/v1"
    dashscope_api_key: Optional[str] = None

    # Embedding 配置
    # embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 旧模型
    # 使用本地下载的BGE模型（支持GPU加速）
    embedding_model: str = "./models/AI-ModelScope/bge-large-zh-v1___5"

    # 设备配置（cpu 或 cuda）
    embedding_device: str = "cuda"  # 使用GPU加速，如果没有GPU则自动降级为cpu

    # 向量数据库配置
    # vector_db_path: str = "../data/vectordb"  # 旧模型的向量库
    vector_db_path: str = "../data/vectordb_bge"  # BGE模型的向量库
    collection_name: str = "hospital_docs"

    # 文档配置
    documents_path: str = "../data/documents"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # Chunk 策略配置
    split_mode: str = "structured_qwen"  # basic | structured_qwen
    qwen_structured_chunk_target: int = 900
    qwen_structured_chunk_max: int = 1200

    # API 配置
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_key: str = "sk_hospital_rag_dev_123456"

    # RAG 配置
    top_k: int = 15
    temperature: float = 0.7
    
    # BM25 配置
    use_bm25: bool = True
    bm25_index_path: str = "../data/bm25_index.pkl"
    
    # Reranker 配置
    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-large"
    reranker_device: str = "cuda"
    
    # 混合检索权重
    vector_weight: float = 0.7
    bm25_weight: float = 0.3

    class Config:
        env_file = str(BACKEND_DIR / ".env")
        case_sensitive = False

    def model_post_init(self, __context):
        self.embedding_model = _resolve_backend_relative_path(self.embedding_model)
        self.vector_db_path = _resolve_chroma_path(self.vector_db_path)
        self.documents_path = _resolve_backend_relative_path(self.documents_path)


settings = Settings()
