"""
BM25 检索服务：基于关键词的传统检索
"""
from typing import List, Tuple, Optional
from langchain.schema import Document
from rank_bm25 import BM25Okapi
import jieba
import pickle
import os


class BM25Retriever:
    """BM25 关键词检索器"""
    
    def __init__(self, documents: Optional[List[Document]] = None):
        self.documents = documents or []
        self.bm25 = None
        self.tokenized_corpus = []
        
        if documents:
            self._build_index()
    
    def _tokenize(self, text: str) -> List[str]:
        """中文分词"""
        return list(jieba.cut(text))
    
    def _build_index(self):
        """构建 BM25 索引"""
        if not self.documents:
            return
        
        print(f"[BM25] 正在构建索引，共 {len(self.documents)} 个文档...")
        
        self.tokenized_corpus = []
        for doc in self.documents:
            tokens = self._tokenize(doc.page_content)
            self.tokenized_corpus.append(tokens)
        
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print("[BM25] 索引构建完成")
    
    def add_documents(self, documents: List[Document]):
        """添加文档并重建索引"""
        self.documents.extend(documents)
        self._build_index()
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        """
        BM25 检索
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            [(Document, score), ...] 按分数降序排列
        """
        if not self.bm25 or not self.documents:
            return []
        
        tokenized_query = self._tokenize(query)
        
        scores = self.bm25.get_scores(tokenized_query)
        
        doc_scores = list(zip(self.documents, scores))
        
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]
    
    def save(self, path: str):
        """保存 BM25 索引到文件"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            'documents': self.documents,
            'tokenized_corpus': self.tokenized_corpus,
            'bm25': self.bm25
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"[BM25] 索引已保存到: {path}")
    
    def load(self, path: str):
        """从文件加载 BM25 索引"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"BM25 索引文件不存在: {path}")
        
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        self.documents = data['documents']
        self.tokenized_corpus = data['tokenized_corpus']
        self.bm25 = data['bm25']
        
        print(f"[BM25] 索引已加载，共 {len(self.documents)} 个文档")
