"""测试当前结构化向量库检索效果。"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

queries = [
    "克罗恩病应该如何处置",
    "克罗恩病治疗方案",
    "胆管结石无胆管炎或胆囊炎如何治疗",
    "肛裂临床路径",
]

vs = VectorStoreService()
vs.load_vectorstore()

for query in queries:
    print("=" * 100)
    print("QUERY:", query)
    results = vs.similarity_search_with_score(query, k=10)
    for idx, (doc, score) in enumerate(results, 1):
        print("-" * 100)
        print(f"#{idx} score={score:.4f}")
        print("file:", doc.metadata.get("file_name"))
        print("section:", doc.metadata.get("section_path"))
        print("mode:", doc.metadata.get("split_mode"))
        print(doc.page_content[:500].replace("\n", " "))
