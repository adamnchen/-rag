"""测试 LLM 驱动的增强检索器"""
import sys
import os

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, backend_dir)
os.chdir(backend_dir)

from app.services.vector_store import VectorStoreService
from app.services.enhanced_retriever import EnhancedRetriever
from app.services.rag_chain import RAGChainService

vs = VectorStoreService()
vs.load_vectorstore()

rag = RAGChainService(vs)
retriever = EnhancedRetriever(vs, llm=rag.llm)

test_queries = [
    "怀孕都42周了还没生怎么办",
    "我肚子疼了三天还拉肚子带血丝",
    "孩子咳嗽发烧5天了一直不好",
    "关节又红又肿走路都疼",
]

for query in test_queries:
    print("\n" + "=" * 70)
    print(f"查询: {query}")

    result = retriever.retrieve(query, top_k=5)

    intent = result["intent"]
    print(f"意图: {intent.get('intent')} (confidence={intent.get('confidence')}, reason={intent.get('reasoning')})")
    print(f"改写: {result['rewritten_queries']}")

    print("\nTop5 结果:")
    for i, (doc, dist) in enumerate(result["results"][:5], 1):
        sim = 1.0 / (1.0 + dist)
        fn = doc.metadata.get("file_name", "?")
        content_short = doc.page_content[:80].replace("\n", " ")
        print(f"  #{i} dist={dist:.4f} sim={sim:.4f} {fn[:40]}")
        print(f"      {content_short}")
