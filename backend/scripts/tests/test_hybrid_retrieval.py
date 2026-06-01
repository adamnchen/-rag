"""
测试混合检索（向量 + BM25）和 Reranker 功能
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.vector_store import VectorStoreService
from app.services.bm25_retriever import BM25Retriever
from app.services.reranker import RerankerService
from app.services.enhanced_retriever import EnhancedRetriever
from app.core.config import settings


def test_bm25_only():
    """测试 BM25 检索"""
    print("\n" + "="*60)
    print("测试 1: BM25 检索")
    print("="*60)
    
    print("\n加载向量数据库...")
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    print("\n构建 BM25 索引...")
    documents = vector_store.vectorstore.get()['documents']
    from langchain.schema import Document
    docs = [Document(page_content=doc) for doc in documents]
    
    bm25 = BM25Retriever(docs)
    
    query = "股骨颈骨折的临床路径是什么？"
    print(f"\n查询: {query}")
    
    results = bm25.search(query, top_k=5)
    
    print(f"\nBM25 检索结果 (Top 5):")
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n[{i}] BM25 分数: {score:.4f}")
        print(f"    内容预览: {doc.page_content[:100]}...")


def test_reranker_only():
    """测试 Reranker"""
    print("\n" + "="*60)
    print("测试 2: Reranker 重排序")
    print("="*60)
    
    print("\n加载向量数据库...")
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    query = "股骨颈骨折的临床路径是什么？"
    print(f"\n查询: {query}")
    
    print("\n向量检索 Top 10...")
    results = vector_store.similarity_search_with_score(query, k=10)
    
    print("\n向量检索结果:")
    for i, (doc, score) in enumerate(results[:5], 1):
        print(f"[{i}] 向量距离: {score:.4f}")
    
    print("\n初始化 Reranker...")
    reranker = RerankerService(
        model_name=settings.reranker_model,
        device=settings.reranker_device
    )
    
    if not reranker.is_available():
        print("[WARN] Reranker 不可用，跳过测试")
        return
    
    print("\n执行 Rerank...")
    reranked = reranker.rerank(query, results, top_k=5)
    
    print("\nRerank 后结果:")
    for i, (doc, score) in enumerate(reranked, 1):
        print(f"[{i}] Rerank 分数: {score:.4f}")
        print(f"    内容预览: {doc.page_content[:100]}...")


def test_hybrid_retrieval():
    """测试完整混合检索流程"""
    print("\n" + "="*60)
    print("测试 3: 混合检索 + Reranker")
    print("="*60)
    
    print("\n加载向量数据库...")
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    print("\n构建 BM25 索引...")
    documents = vector_store.vectorstore.get()['documents']
    from langchain.schema import Document
    docs = [Document(page_content=doc) for doc in documents]
    bm25 = BM25Retriever(docs)
    
    print("\n初始化 Reranker...")
    reranker = RerankerService(
        model_name=settings.reranker_model,
        device=settings.reranker_device
    )
    
    print("\n初始化增强检索器...")
    try:
        from langchain_community.chat_models import ChatTongyi
        llm = ChatTongyi(
            model_name="qwen-plus",
            temperature=0,
            dashscope_api_key=settings.dashscope_api_key,
        ) if settings.dashscope_api_key else None
    except:
        llm = None
    
    retriever = EnhancedRetriever(
        vector_store_service=vector_store,
        llm=llm,
        bm25_retriever=bm25,
        reranker=reranker
    )
    
    query = "我肚子疼了三天还拉肚子带血丝，可能是什么问题？"
    print(f"\n查询: {query}")
    
    print("\n执行混合检索...")
    result = retriever.retrieve(query, top_k=5)
    
    print(f"\n意图识别: {result['intent']['intent']}")
    print(f"Query 改写: {result['rewritten_queries']}")
    
    print(f"\n最终检索结果 (Top 5):")
    for i, (doc, score) in enumerate(result['results'], 1):
        file_name = doc.metadata.get('file_name', 'Unknown')
        print(f"\n[{i}] 分数: {score:.4f}")
        print(f"    文档: {file_name}")
        print(f"    内容: {doc.page_content[:150]}...")


def main():
    """运行所有测试"""
    print("\n" + "#"*60)
    print("# 混合检索和 Reranker 功能测试")
    print("#"*60)
    
    try:
        test_bm25_only()
    except Exception as e:
        print(f"\n[ERROR] BM25 测试失败: {e}")
    
    try:
        test_reranker_only()
    except Exception as e:
        print(f"\n[ERROR] Reranker 测试失败: {e}")
    
    try:
        test_hybrid_retrieval()
    except Exception as e:
        print(f"\n[ERROR] 混合检索测试失败: {e}")
    
    print("\n" + "="*60)
    print("测试完成")
    print("="*60)


if __name__ == "__main__":
    main()
