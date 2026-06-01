"""测试分离检索策略是否能检索到项目库文档"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService
from app.core.config import settings

def main():
    print("="*60)
    print("测试分离检索策略")
    print("="*60)
    
    # 加载向量库
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    query = "咳嗽发热3天"
    print(f"\n查询: {query}\n")
    
    # 测试1: 检索项目库文档
    print("【测试1】只检索项目库文档:")
    print("-"*60)
    try:
        item_results = vector_store.similarity_search_with_score(
            query, k=10, filter_dict={"doc_type": "medical_item"}
        )
        
        if len(item_results) > 0:
            print(f"✓ 找到 {len(item_results)} 个项目库文档:\n")
            for i, (doc, score) in enumerate(item_results[:5], 1):
                print(f"[{i}] 距离: {score:.4f}")
                print(f"    文件: {doc.metadata.get('file_name', 'unknown')}")
                print(f"    内容预览: {doc.page_content[:100]}...\n")
        else:
            print("✗ 未找到项目库文档")
    except Exception as e:
        print(f"✗ 检索失败: {e}")
    
    # 测试2: 检索临床路径文档
    print("\n【测试2】只检索临床路径文档:")
    print("-"*60)
    try:
        clinical_results = vector_store.similarity_search_with_score(
            query, k=10, filter_dict={"doc_type": {"$ne": "medical_item"}}
        )
        
        if len(clinical_results) > 0:
            print(f"✓ 找到 {len(clinical_results)} 个临床路径文档:\n")
            for i, (doc, score) in enumerate(clinical_results[:5], 1):
                print(f"[{i}] 距离: {score:.4f}")
                print(f"    文件: {doc.metadata.get('file_name', 'unknown')}\n")
        else:
            print("✗ 未找到临床路径文档")
    except Exception as e:
        print(f"✗ 检索失败: {e}")
    
    # 测试3: 混合检索（分离检索策略）
    print("\n【测试3】分离检索策略（项目库 + 临床路径）:")
    print("-"*60)
    try:
        item_results = vector_store.similarity_search_with_score(
            query, k=10, filter_dict={"doc_type": "medical_item"}
        )
        clinical_results = vector_store.similarity_search_with_score(
            query, k=10, filter_dict={"doc_type": {"$ne": "medical_item"}}
        )
        
        combined_results = item_results + clinical_results
        
        print(f"✓ 总共检索到 {len(combined_results)} 个文档")
        print(f"  - 项目库文档: {len(item_results)} 个")
        print(f"  - 临床路径文档: {len(clinical_results)} 个\n")
        
        print("前10个结果:")
        for i, (doc, score) in enumerate(combined_results[:10], 1):
            doc_type = doc.metadata.get('doc_type', 'unknown')
            marker = "【项目库】" if doc_type == 'medical_item' else "【临床路径】"
            print(f"[{i}] {marker} 距离: {score:.4f} | {doc.metadata.get('file_name', 'unknown')}")
        
        if len(item_results) > 0:
            print("\n✓ 分离检索策略成功！项目库文档能够被检索到")
        else:
            print("\n✗ 项目库文档仍未被检索到，可能是文档没有正确标记 doc_type")
            
    except Exception as e:
        print(f"✗ 检索失败: {e}")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
