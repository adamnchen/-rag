"""快速检查向量库状态"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService
from app.core.config import settings

print("=" * 60)
print("当前配置:")
print(f"  split_mode: {settings.split_mode}")
print(f"  vector_db_path: {settings.vector_db_path}")
print("=" * 60)

try:
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    collection = vs.vectorstore._collection
    all_docs = collection.get()
    
    total = len(all_docs['documents'])
    print(f"\n向量库状态:")
    print(f"  总 chunk 数: {total}")
    
    if total > 0:
        first_chunk = all_docs['documents'][0]
        first_meta = all_docs['metadatas'][0]
        
        print(f"\n第1个 chunk 信息:")
        print(f"  文件名: {first_meta.get('file_name', '未知')}")
        print(f"  split_mode: {first_meta.get('split_mode', '未知')}")
        print(f"  section_path: {first_meta.get('section_path', '无')}")
        print(f"\n  内容前200字:")
        print(f"  {first_chunk[:200]}")
        
        # 检查是否有结构化标记
        has_structure = "【文档】" in first_chunk or "【章节】" in first_chunk
        print(f"\n  包含结构化标记: {'是' if has_structure else '否'}")
        
        if not has_structure:
            print("\n⚠ 警告: 当前向量库是旧版 basic 切分，需要重建!")
            print("  执行: python init_rag.py")
    
    print("\n" + "=" * 60)
    
except Exception as e:
    print(f"\n错误: {e}")
    import traceback
    traceback.print_exc()
