"""
向量数据库服务：负责向量存储和检索
"""
from typing import List, Optional
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from app.core.config import settings
import os


class VectorStoreService:
    """向量数据库服务"""
    
    def __init__(self):
        self.embeddings = self._init_embeddings()
        self.vectorstore: Optional[Chroma] = None
    
    def _init_embeddings(self):
        """初始化 Embedding 模型（支持GPU加速）"""
        print(f"正在加载 Embedding 模型: {settings.embedding_model}")
        print(f"设备: {settings.embedding_device}")
        
        import torch
        device = settings.embedding_device
        if device == 'cuda' and not torch.cuda.is_available():
            print("[WARN] CUDA不可用，降级为CPU")
            device = 'cpu'
        
        embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={'device': device},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        if device == 'cuda':
            print(f"[OK] Embedding 模型加载完成（GPU加速，显存占用: {torch.cuda.memory_allocated() / 1024**2:.2f} MB）")
        else:
            print("[OK] Embedding 模型加载完成（CPU模式）")
        
        return embeddings
    
    def create_vectorstore(self, documents: List[Document]) -> Chroma:
        """创建新的向量数据库"""
        print(f"正在创建向量数据库，共 {len(documents)} 个文档片段...")
        
        # 确保目录存在
        os.makedirs(settings.vector_db_path, exist_ok=True)
        
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=settings.vector_db_path,
            collection_name=settings.collection_name
        )
        
        # 持久化
        self.vectorstore.persist()
        print("[OK] 向量数据库创建完成并已持久化")
        
        return self.vectorstore
    
    def load_vectorstore(self) -> Chroma:
        """加载已存在的向量数据库"""
        if not os.path.exists(settings.vector_db_path):
            raise FileNotFoundError(f"向量数据库不存在: {settings.vector_db_path}")
        
        print("正在加载向量数据库...")
        self.vectorstore = Chroma(
            persist_directory=settings.vector_db_path,
            embedding_function=self.embeddings,
            collection_name=settings.collection_name
        )
        
        print("[OK] 向量数据库加载完成")
        return self.vectorstore
    
    def add_documents(self, documents: List[Document]):
        """向现有数据库添加文档"""
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化，请先调用 load_vectorstore 或 create_vectorstore")
        
        self.vectorstore.add_documents(documents)
        self.vectorstore.persist()
        print(f"[OK] 已添加 {len(documents)} 个文档片段")
    
    def similarity_search_with_score(self, query: str, k: int = 5, filter_dict: dict = None):
        """相似度搜索（带分数）
        
        Args:
            query: 查询文本
            k: 返回结果数量
            filter_dict: 过滤条件，例如 {"doc_type": "medical_item"}
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        if filter_dict:
            results = self.vectorstore.similarity_search_with_score(
                query, k=k, filter=filter_dict
            )
        else:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results
    
    def search_by_doc_type(self, query: str, doc_type: str, k: int = 10):
        """按文档类型检索
        
        Args:
            query: 查询文本
            doc_type: 文档类型，如 "medical_item" 或 "clinical_path"
            k: 返回结果数量
        """
        return self.similarity_search_with_score(
            query, k=k, filter_dict={"doc_type": doc_type}
        )
    
    def smart_search_with_threshold(self, query: str, filter_dict: dict = None, 
                                    max_candidates: int = 50, 
                                    distance_threshold: float = 1.2,
                                    min_results: int = 3,
                                    max_results: int = 15):
        """基于相似度阈值的智能检索
        
        Args:
            query: 查询文本
            filter_dict: 过滤条件
            max_candidates: 最大候选文档数（先检索这么多，再过滤）
            distance_threshold: 距离阈值，小于此值的文档被认为是相关的
            min_results: 最少返回文档数（即使不够相关也返回）
            max_results: 最多返回文档数（即使有更多相关文档也只返回这么多）
        
        Returns:
            过滤后的相关文档列表
        """
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        # 先检索较多的候选文档
        if filter_dict:
            candidates = self.vectorstore.similarity_search_with_score(
                query, k=max_candidates, filter=filter_dict
            )
        else:
            candidates = self.vectorstore.similarity_search_with_score(
                query, k=max_candidates
            )
        
        if len(candidates) == 0:
            return []
        
        # 根据距离阈值过滤
        relevant_docs = [(doc, score) for doc, score in candidates if score <= distance_threshold]
        
        # 如果相关文档太少，放宽阈值或返回最相关的min_results个
        if len(relevant_docs) < min_results:
            relevant_docs = candidates[:min_results]
        
        # 如果相关文档太多，只取最相关的max_results个
        if len(relevant_docs) > max_results:
            relevant_docs = relevant_docs[:max_results]
        
        return relevant_docs
    
    def get_retriever(self, k: int = None):
        """获取检索器"""
        if self.vectorstore is None:
            raise ValueError("向量数据库未初始化")
        
        if k is None:
            k = settings.top_k
        
        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )
