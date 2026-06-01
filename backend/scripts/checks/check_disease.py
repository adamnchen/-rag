"""
检查特定疾病在向量数据库中的文档
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

def check_disease_documents(disease_name):
    """检查向量数据库中是否包含特定疾病的文档"""
    print(f"正在检查'{disease_name}'相关文档...")
    
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    # 获取所有文档
    collection = vs.vectorstore._collection
    all_docs = collection.get()
    
    # 查找包含疾病名称的文档
    found_files = set()
    found_contents = []
    
    for i, (metadata, content) in enumerate(zip(all_docs['metadatas'], all_docs['documents'])):
        file_name = metadata.get('file_name', '')
        if disease_name in file_name or disease_name in content:
            found_files.add(file_name)
            if disease_name in content:
                found_contents.append({
                    'file': file_name,
                    'preview': content[:200]
                })
    
    print(f"\n找到 {len(found_files)} 个包含'{disease_name}'的文件:")
    for file in sorted(found_files):
        print(f"  - {file}")
    
    if found_contents:
        print(f"\n内容中包含'{disease_name}'的片段示例:")
        for item in found_contents[:3]:
            print(f"\n文件: {item['file']}")
            print(f"内容: {item['preview']}...")
    
    # 测试向量检索
    print(f"\n\n测试向量检索'{disease_name}':")
    results = vs.similarity_search_with_score(disease_name, k=5)
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n[{i}] 相似度: {score:.4f}")
        print(f"    文件: {doc.metadata.get('file_name', 'unknown')}")
        print(f"    内容: {doc.page_content[:150]}...")

if __name__ == "__main__":
    diseases = ["克罗恩", "克罗恩病", "慢性扁桃体炎"]
    
    for disease in diseases:
        print("=" * 80)
        check_disease_documents(disease)
        print("\n")
