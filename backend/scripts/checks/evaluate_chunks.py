"""
评估文档切分(chunk)效果的脚本
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService
from app.services.document_processor import DocumentProcessor
from app.core.config import settings
import statistics


def evaluate_chunk_quality():
    """评估 chunk 质量的多个维度"""
    
    print("=" * 80)
    print("文档切分(Chunk)效果评估报告")
    print("=" * 80)
    
    # 1. 加载向量数据库
    print("\n[1/5] 加载向量数据库...")
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    collection = vs.vectorstore._collection
    all_docs = collection.get()
    
    total_chunks = len(all_docs['documents'])
    print(f"总文档片段数: {total_chunks}")
    
    # 2. 分析 chunk 大小分布
    print("\n[2/5] 分析 Chunk 大小分布...")
    chunk_lengths = [len(doc) for doc in all_docs['documents']]
    
    print(f"\n配置的 chunk_size: {settings.chunk_size}")
    print(f"配置的 chunk_overlap: {settings.chunk_overlap}")
    print(f"\n实际 Chunk 大小统计:")
    print(f"  - 最小: {min(chunk_lengths)} 字符")
    print(f"  - 最大: {max(chunk_lengths)} 字符")
    print(f"  - 平均: {statistics.mean(chunk_lengths):.1f} 字符")
    print(f"  - 中位数: {statistics.median(chunk_lengths):.1f} 字符")
    print(f"  - 标准差: {statistics.stdev(chunk_lengths):.1f}")
    
    # 大小分布
    size_ranges = {
        '0-200': 0,
        '200-400': 0,
        '400-600': 0,
        '600-800': 0,
        '800+': 0
    }
    
    for length in chunk_lengths:
        if length < 200:
            size_ranges['0-200'] += 1
        elif length < 400:
            size_ranges['200-400'] += 1
        elif length < 600:
            size_ranges['400-600'] += 1
        elif length < 800:
            size_ranges['600-800'] += 1
        else:
            size_ranges['800+'] += 1
    
    print(f"\nChunk 大小分布:")
    for range_name, count in size_ranges.items():
        percentage = (count / total_chunks) * 100
        print(f"  {range_name:10s}: {count:4d} ({percentage:5.1f}%)")
    
    # 3. 分析文件覆盖情况
    print("\n[3/5] 分析文件覆盖情况...")
    file_chunk_count = {}
    
    for metadata in all_docs['metadatas']:
        file_name = metadata.get('file_name', 'unknown')
        file_chunk_count[file_name] = file_chunk_count.get(file_name, 0) + 1
    
    unique_files = len(file_chunk_count)
    chunks_per_file = [count for count in file_chunk_count.values()]
    
    print(f"\n文件覆盖统计:")
    print(f"  - 唯一文件数: {unique_files}")
    print(f"  - 平均每个文件的 chunk 数: {statistics.mean(chunks_per_file):.1f}")
    print(f"  - 最多 chunk 的文件: {max(chunks_per_file)} 个")
    print(f"  - 最少 chunk 的文件: {min(chunks_per_file)} 个")
    
    # 找出 chunk 最多和最少的文件
    sorted_files = sorted(file_chunk_count.items(), key=lambda x: x[1], reverse=True)
    
    print(f"\nChunk 数量最多的前 5 个文件:")
    for file_name, count in sorted_files[:5]:
        print(f"  - {file_name}: {count} 个 chunk")
    
    print(f"\nChunk 数量最少的前 5 个文件:")
    for file_name, count in sorted_files[-5:]:
        print(f"  - {file_name}: {count} 个 chunk")
    
    # 4. 内容完整性检查
    print("\n[4/5] 检查关键信息完整性...")
    
    # 检查是否包含关键医学术语
    key_terms = {
        '临床路径': 0,
        '诊断标准': 0,
        '治疗方案': 0,
        '适应症': 0,
        '禁忌症': 0,
        '并发症': 0,
        '检查项目': 0,
        '药物治疗': 0
    }
    
    for doc in all_docs['documents']:
        for term in key_terms:
            if term in doc:
                key_terms[term] += 1
    
    print(f"\n关键医学术语出现频率:")
    for term, count in sorted(key_terms.items(), key=lambda x: x[1], reverse=True):
        percentage = (count / total_chunks) * 100
        print(f"  - {term}: {count} 次 ({percentage:.1f}% 的 chunk)")
    
    # 5. 检索质量测试
    print("\n[5/5] 检索质量测试...")
    
    test_queries = [
        "克罗恩病",
        "慢性扁桃体炎",
        "股骨颈骨折",
        "急性胰腺炎",
        "冠状动脉旁路移植术"
    ]
    
    print(f"\n测试 {len(test_queries)} 个查询的检索准确度:")
    
    accurate_count = 0
    
    for query in test_queries:
        results = vs.similarity_search_with_score(query, k=5)
        
        # 检查前5个结果中是否有相关文档
        found_relevant = False
        best_score = results[0][1] if results else float('inf')
        best_file = results[0][0].metadata.get('file_name', '') if results else ''
        
        for doc, score in results:
            file_name = doc.metadata.get('file_name', '')
            # 简单的相关性判断：文件名中包含查询关键词
            if any(keyword in file_name for keyword in query.split()):
                found_relevant = True
                break
        
        status = "[OK]" if found_relevant else "[FAIL]"
        accurate_count += 1 if found_relevant else 0
        
        print(f"  {status} '{query}'")
        print(f"      最佳匹配: {best_file} (相似度: {best_score:.4f})")
    
    accuracy_rate = (accurate_count / len(test_queries)) * 100
    print(f"\n检索准确率: {accurate_count}/{len(test_queries)} ({accuracy_rate:.1f}%)")
    
    # 6. 生成评估总结和建议
    print("\n" + "=" * 80)
    print("评估总结与优化建议")
    print("=" * 80)
    
    issues = []
    recommendations = []
    
    # 检查 chunk 大小是否合理
    avg_length = statistics.mean(chunk_lengths)
    if avg_length < 300:
        issues.append("平均 chunk 大小偏小，可能导致上下文信息不足")
        recommendations.append(f"建议将 chunk_size 从 {settings.chunk_size} 增加到 800-1000")
    elif avg_length > 1000:
        issues.append("平均 chunk 大小偏大，可能影响检索精度")
        recommendations.append(f"建议将 chunk_size 从 {settings.chunk_size} 减少到 500-800")
    
    # 检查 chunk 大小分布
    if size_ranges['0-200'] / total_chunks > 0.3:
        issues.append(f"有 {size_ranges['0-200']/total_chunks*100:.1f}% 的 chunk 小于 200 字符")
        recommendations.append("考虑增加 chunk_size 或调整文档切分策略")
    
    # 检查检索准确率
    if accuracy_rate < 60:
        issues.append(f"检索准确率较低 ({accuracy_rate:.1f}%)")
        recommendations.append("建议实施混合检索策略（向量检索 + 关键词检索）")
        recommendations.append("考虑更换为医学领域的 Embedding 模型")
    
    # 检查 overlap
    if settings.chunk_overlap / settings.chunk_size < 0.1:
        issues.append("chunk_overlap 比例过小，可能导致上下文断裂")
        recommendations.append(f"建议将 chunk_overlap 从 {settings.chunk_overlap} 增加到 {int(settings.chunk_size * 0.15)}")
    
    if issues:
        print("\n发现的问题:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
    else:
        print("\n未发现明显问题")
    
    if recommendations:
        print("\n优化建议:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")
    
    print("\n" + "=" * 80)
    print("评估完成")
    print("=" * 80)


if __name__ == "__main__":
    evaluate_chunk_quality()
