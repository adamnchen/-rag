"""检查当前向量库状态"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

try:
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    collection = vs.vectorstore._collection
    all_docs = collection.get(limit=1)
    
    if all_docs['documents']:
        first_chunk = all_docs['documents'][0]
        first_meta = all_docs['metadatas'][0]
        
        print(f"文件名: {first_meta.get('file_name', '未知')}")
        print(f"split_mode: {first_meta.get('split_mode', '未知')}")
        print(f"section_path: {first_meta.get('section_path', '无')}")
        print(f"\n内容前300字:\n{first_chunk[:300]}")
        
        has_structure = "【文档】" in first_chunk or "【章节】" in first_chunk
        print(f"\n结构化标记: {'存在' if has_structure else '不存在'}")
        
        if not has_structure:
            print("\n需要重建向量库")
            sys.exit(1)
        else:
            print("\n向量库已是结构化版本")
            sys.exit(0)
    else:
        print("向量库为空，需要初始化")
        sys.exit(1)
        
except Exception as e:
    print(f"错误: {e}")
    sys.exit(1)
