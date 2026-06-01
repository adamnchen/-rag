"""
调试脚本：查看实际检索到的文档metadata格式
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.vector_store import VectorStoreService
from app.services.enhanced_retriever import EnhancedRetriever
from app.core.config import settings

# 初始化
print("初始化向量数据库...")
vector_store_service = VectorStoreService()
vector_store_service.load_vectorstore()

# 测试一个查询
query = "股骨颈骨折的临床路径是什么？"
print(f"\n查询: {query}\n")

# 检索
results = vector_store_service.similarity_search_with_score(query, k=5)

print(f"检索到 {len(results)} 个文档:\n")
print("="*80)

for i, (doc, score) in enumerate(results, 1):
    print(f"\n[{i}] 相似度分数: {score:.4f}")
    print(f"Metadata: {doc.metadata}")
    print(f"内容预览: {doc.page_content[:200]}...")
    print("-"*80)

print("\n\n关键信息:")
print("="*80)
for i, (doc, score) in enumerate(results, 1):
    source = doc.metadata.get('source', 'N/A')
    doc_id = doc.metadata.get('doc_id', 'N/A')
    doc_type = doc.metadata.get('doc_type', 'N/A')
    print(f"[{i}] source={source}")
    print(f"    doc_id={doc_id}")
    print(f"    doc_type={doc_type}")
