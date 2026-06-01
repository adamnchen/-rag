"""验证向量库中是否包含项目库文档"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

def main():
    print("正在加载向量数据库...")
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    # 获取向量库中的所有文档
    collection = vs.vectorstore._collection
    all_data = collection.get()
    
    total_docs = len(all_data['ids'])
    print(f"\n向量库总文档数: {total_docs}")
    
    # 统计项目库文档
    medical_item_docs = []
    for i, (doc_id, metadata, content) in enumerate(zip(all_data['ids'], all_data['metadatas'], all_data['documents'])):
        if metadata and metadata.get('doc_type') == 'medical_item':
            medical_item_docs.append({
                'id': doc_id,
                'file_name': metadata.get('file_name', 'unknown'),
                'item_name': metadata.get('item_name', 'unknown'),
                'price': metadata.get('price', 'unknown'),
                'content_preview': content[:100]
            })
    
    print(f"\n项目库文档数: {len(medical_item_docs)}")
    
    if medical_item_docs:
        print("\n前10个项目库文档示例:")
        for i, doc in enumerate(medical_item_docs[:10], 1):
            print(f"\n{i}. {doc['item_name']}")
            print(f"   价格: {doc['price']}元")
            print(f"   文件名: {doc['file_name']}")
            print(f"   内容: {doc['content_preview']}...")
    else:
        print("\n⚠️ 警告: 向量库中没有找到任何项目库文档!")
        print("这说明项目库可能没有成功录入向量库。")
        print("\n请运行以下命令录入项目库:")
        print("python add_items_simple.py")
    
    # 测试检索项目库文档
    print("\n" + "="*60)
    print("测试检索: 血常规")
    print("="*60)
    
    results = vs.similarity_search_with_score("血常规", k=10)
    
    print(f"\n检索到 {len(results)} 个结果:\n")
    
    for i, (doc, score) in enumerate(results, 1):
        doc_type = doc.metadata.get('doc_type', 'unknown')
        file_name = doc.metadata.get('file_name', 'unknown')
        print(f"[{i}] 距离: {score:.4f} | 类型: {doc_type} | 文件: {file_name}")
        print(f"    内容: {doc.page_content[:80]}...")
        print()

if __name__ == "__main__":
    main()
