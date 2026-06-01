"""
快速测试单个查询的检索效果
用于快速验证和调试

使用方法:
python quick_test.py "怀孕都42周了还没生怎么办？"
"""

import sys
import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.vector_store import VectorStoreService
from app.services.enhanced_retriever import EnhancedRetriever
from app.core.config import settings


def quick_test(query: str, top_k: int = 10):
    """快速测试单个查询"""
    print(f"\n{'='*60}")
    print(f"查询: {query}")
    print(f"{'='*60}\n")
    
    # 初始化服务
    print("初始化向量数据库...")
    vector_store_service = VectorStoreService()
    vector_store_service.load_vectorstore()
    
    # 初始化增强检索器
    try:
        from langchain_community.chat_models import ChatTongyi
        llm = ChatTongyi(
            model_name="qwen-plus",
            temperature=0,
            dashscope_api_key=settings.dashscope_api_key,
        ) if settings.dashscope_api_key else None
        retriever = EnhancedRetriever(vector_store_service, llm=llm)
        print("已启用增强检索器\n")
    except Exception as e:
        print(f"增强检索器初始化失败，使用基础检索: {e}\n")
        retriever = None
    
    # 执行检索
    if retriever:
        result = retriever.retrieve(query, top_k=top_k)
        
        print(f"意图识别: {result['intent']['intent']}")
        print(f"置信度: {result['intent']['confidence']:.2f}")
        print(f"推理: {result['intent']['reasoning']}\n")
        
        print(f"Query改写:")
        for i, q in enumerate(result['rewritten_queries'], 1):
            print(f"  {i}. {q}")
        print()
        
        retrieved_docs = result['results']
    else:
        retrieved_docs = vector_store_service.similarity_search_with_score(
            query, k=top_k
        )
    
    # 显示检索结果
    print(f"检索结果 (Top {len(retrieved_docs)}):")
    print(f"{'='*60}\n")
    
    for i, (doc, score) in enumerate(retrieved_docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        doc_type = doc.metadata.get('doc_type', 'unknown')
        
        # 提取文件名
        if '\\' in source or '/' in source:
            filename = source.split('\\')[-1].split('/')[-1]
        else:
            filename = source
        
        print(f"[{i}] 相似度: {score:.4f}")
        print(f"    文档: {filename}")
        print(f"    类型: {doc_type}")
        print(f"    内容预览: {doc.page_content[:150]}...")
        print()
    
    # 简单的命中分析
    print(f"{'='*60}")
    print("快速分析:")
    print(f"{'='*60}")
    
    avg_score = sum(score for _, score in retrieved_docs) / len(retrieved_docs)
    print(f"平均相似度: {avg_score:.4f}")
    
    top5_scores = [score for _, score in retrieved_docs[:5]]
    if top5_scores:
        print(f"Top5平均: {sum(top5_scores)/len(top5_scores):.4f}")
    
    # 相似度阈值分析
    high_quality = sum(1 for _, score in retrieved_docs if score < 1.0)
    medium_quality = sum(1 for _, score in retrieved_docs if 1.0 <= score < 1.3)
    low_quality = sum(1 for _, score in retrieved_docs if score >= 1.3)
    
    print(f"\n相似度分布:")
    print(f"  高质量 (< 1.0): {high_quality}")
    print(f"  中等 (1.0-1.3): {medium_quality}")
    print(f"  低质量 (>= 1.3): {low_quality}")
    
    if high_quality >= 3:
        print("\n✓ 检索质量良好，有足够的高相似度结果")
    elif medium_quality >= 5:
        print("\n○ 检索质量一般，可能需要优化")
    else:
        print("\n✗ 检索质量较差，建议检查Embedding模型或Chunking策略")


def main():
    if len(sys.argv) < 2:
        print("使用方法: python quick_test.py \"查询内容\" [top_k]")
        print("\n示例:")
        print('  python quick_test.py "怀孕都42周了还没生怎么办？"')
        print('  python quick_test.py "股骨颈骨折的临床路径" 5')
        sys.exit(1)
    
    query = sys.argv[1]
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    
    quick_test(query, top_k)


if __name__ == "__main__":
    main()
