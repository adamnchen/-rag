"""查看向量库中的原始 chunk 数据"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService

print("=" * 80)
print("向量库原始数据查看")
print("=" * 80)

vs = VectorStoreService()
vs.load_vectorstore()

collection = vs.vectorstore._collection
all_docs = collection.get()

total = len(all_docs['documents'])
print(f"\n总 chunk 数: {total}")

# 显示前 10 个 chunk 的详细信息
print(f"\n前 10 个 chunk 的详细信息:")
print("=" * 80)

for i in range(min(10, total)):
    doc = all_docs['documents'][i]
    meta = all_docs['metadatas'][i]
    
    print(f"\n[Chunk {i+1}]")
    print(f"文件名: {meta.get('file_name', '未知')}")
    print(f"来源: {meta.get('source', '未知')}")
    print(f"chunk_id: {meta.get('chunk_id', '未知')}")
    print(f"split_mode: {meta.get('split_mode', '未知')}")
    print(f"section_path: {meta.get('section_path', '无')}")
    print(f"\n内容 (前 500 字):")
    print("-" * 80)
    print(doc[:500])
    print("-" * 80)

# 统计信息
print(f"\n\n统计信息:")
print("=" * 80)

# 按文件统计
file_counts = {}
for meta in all_docs['metadatas']:
    fname = meta.get('file_name', '未知')
    file_counts[fname] = file_counts.get(fname, 0) + 1

print(f"\n文件数量: {len(file_counts)}")
print(f"\n每个文件的 chunk 数量 (前 20 个):")
sorted_files = sorted(file_counts.items(), key=lambda x: x[1], reverse=True)
for fname, count in sorted_files[:20]:
    print(f"  {fname}: {count} 个 chunk")

# Chunk 大小分布
chunk_lengths = [len(doc) for doc in all_docs['documents']]
import statistics
print(f"\nChunk 大小统计:")
print(f"  最小: {min(chunk_lengths)} 字符")
print(f"  最大: {max(chunk_lengths)} 字符")
print(f"  平均: {statistics.mean(chunk_lengths):.1f} 字符")
print(f"  中位数: {statistics.median(chunk_lengths):.1f} 字符")

print("\n" + "=" * 80)
