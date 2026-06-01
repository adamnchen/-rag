"""测试病历描述能否检索到项目库文档"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

def main():
    print("正在加载向量数据库...")
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    # 测试病历描述的检索
    query = """主诉:咳嗽发热3天
病史:咳嗽发热3天,体温最高38.5℃,伴有咽痛,无胸痛气促。"""
    
    print(f"\n查询: {query}")
    print("="*60)
    
    results = vs.similarity_search_with_score(query, k=20)
    
    print(f"\n检索到 {len(results)} 个结果:\n")
    
    medical_item_count = 0
    clinical_path_count = 0
    
    for i, (doc, score) in enumerate(results, 1):
        doc_type = doc.metadata.get('doc_type', 'unknown')
        file_name = doc.metadata.get('file_name', 'unknown')
        
        if doc_type == 'medical_item':
            medical_item_count += 1
            marker = "【项目库】"
        else:
            clinical_path_count += 1
            marker = "【临床路径】"
        
        print(f"[{i}] 距离: {score:.4f} | {marker} | 文件: {file_name}")
        print(f"    内容: {doc.page_content[:80]}...")
        print()
    
    print("="*60)
    print(f"统计结果:")
    print(f"  项目库文档: {medical_item_count} 个")
    print(f"  临床路径文档: {clinical_path_count} 个")
    print("="*60)
    
    if medical_item_count == 0:
        print("\n⚠️ 问题发现: 用病历描述检索时，检索不到任何项目库文档！")
        print("\n原因分析:")
        print("1. 病历描述（症状）与项目库文档（项目名称、分类、价格）的语义相似度太低")
        print("2. 项目库文档内容太简短，缺少与症状相关的描述")
        print("3. 向量检索优先返回了与症状更相关的临床路径文档")
        print("\n解决方案:")
        print("需要在项目库文档中增加更多与症状、疾病相关的描述，提高语义相似度")

if __name__ == "__main__":
    main()
