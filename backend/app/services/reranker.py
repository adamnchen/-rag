"""
Reranker 服务：使用 BGE Reranker 模型进行精排
"""
from typing import List, Tuple
from langchain.schema import Document
import torch


class RerankerService:
    """BGE Reranker 重排序服务"""
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-large", device: str = "cuda"):
        """
        初始化 Reranker
        
        Args:
            model_name: Reranker 模型名称
            device: 设备 (cuda/cpu)
        """
        self.device = device
        if device == 'cuda' and not torch.cuda.is_available():
            print("[WARN] CUDA不可用，Reranker 降级为CPU")
            self.device = 'cpu'
        
        self.model = None
        self.model_name = model_name
        self._load_model()
    
    def _load_model(self):
        """加载 Reranker 模型"""
        try:
            from FlagEmbedding import FlagReranker
            
            print(f"[Reranker] 正在加载模型: {self.model_name}")
            print(f"[Reranker] 设备: {self.device}")
            
            self.model = FlagReranker(
                self.model_name,
                use_fp16=True if self.device == 'cuda' else False
            )
            
            if self.device == 'cuda':
                print(f"[Reranker] 模型加载完成（GPU加速）")
            else:
                print("[Reranker] 模型加载完成（CPU模式）")
                
        except Exception as e:
            print(f"[ERROR] Reranker 模型加载失败: {e}")
            self.model = None
    
    def rerank(
        self, 
        query: str, 
        documents: List[Tuple[Document, float]], 
        top_k: int = 10
    ) -> List[Tuple[Document, float]]:
        """
        对检索结果进行重排序
        
        Args:
            query: 查询文本
            documents: [(Document, score), ...] 初始检索结果
            top_k: 返回前 K 个结果
            
        Returns:
            [(Document, rerank_score), ...] 重排序后的结果，按分数降序
        """
        if not self.model or not documents:
            return documents[:top_k]
        
        try:
            pairs = [[query, doc.page_content] for doc, _ in documents]
            
            scores = self.model.compute_score(pairs)
            
            if not isinstance(scores, list):
                scores = [scores]
            
            reranked = list(zip([doc for doc, _ in documents], scores))
            
            reranked.sort(key=lambda x: x[1], reverse=True)
            
            return reranked[:top_k]
            
        except Exception as e:
            print(f"[ERROR] Rerank 失败: {e}")
            return documents[:top_k]
    
    def is_available(self) -> bool:
        """检查 Reranker 是否可用"""
        return self.model is not None
