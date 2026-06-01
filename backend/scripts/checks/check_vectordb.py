"""
检查向量数据库内容的脚本
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

def main():
    print("正在加载向量数据库...")
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    # 测试查询
    query = "慢性扁桃体炎"
    print(f"\n查询: {query}")
    print("=" * 60)
    
    results = vs.similarity_search_with_score(query, k=10)
    
    print(f"\n检索到 {len(results)} 个结果:\n")
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"[{i}] 相似度: {score:.4f}")
        print(f"    文件名: {doc.metadata.get('file_name', 'unknown')}")
        print(f"    来源: {doc.metadata.get('source', 'unknown')}")
        print(f"    内容预览: {doc.page_content[:100]}...")
        print()
    
    # 检查数据库中的所有文档
    print("\n" + "=" * 60)
    print("检查数据库中包含'扁桃体'的文档:")
    print("=" * 60)
    
    collection = vs.vectorstore._collection
    all_docs = collection.get()
    
    tonsil_docs = []
    for i, (doc_id, metadata, content) in enumerate(zip(all_docs['ids'], all_docs['metadatas'], all_docs['documents'])):
        if '扁桃体' in content or (metadata and '扁桃体' in metadata.get('file_name', '')):
            tonsil_docs.append({
                'id': doc_id,
                'file_name': metadata.get('file_name', 'unknown'),
                'content_preview': content[:100]
            })
    
    if tonsil_docs:
        print(f"\n找到 {len(tonsil_docs)} 个包含'扁桃体'的文档片段:")
        for doc in tonsil_docs[:5]:
            print(f"\n文件名: {doc['file_name']}")
            print(f"内容: {doc['content_preview']}...")
    else:
        print("\n未找到包含'扁桃体'的文档!")
        print("这说明文档可能没有被正确加载到向量数据库中。")

if __name__ == "__main__":
    main()
