"""
诊断脚本：分析 Top5 vs Top200 检索差异
检查目标文档在检索结果中的排名位置和语义相关性分布
"""
import sys
import os

backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, backend_dir)
os.chdir(backend_dir)

from app.services.vector_store import VectorStoreService
from collections import defaultdict


def distance_to_similarity(distance: float) -> float:
    """将距离分数转换为相似度分数 (0-1)"""
    if distance < 0:
        return 0.0
    return 1.0 / (1.0 + distance)


def analyze_retrieval(query: str, target_keywords: list, top_k_small: int = 5, top_k_large: int = 200):
    """
    分析检索结果，找出目标文档的排名位置
    """
    print("=" * 80)
    print("检索诊断分析")
    print("=" * 80)
    print(f"\n查询: {query}")
    print(f"目标关键词: {target_keywords}")
    print(f"对比范围: Top{top_k_small} vs Top{top_k_large}")
    
    print("\n正在加载向量数据库...")
    vs = VectorStoreService()
    vs.load_vectorstore()
    
    print(f"\n正在检索 Top{top_k_large}...")
    results = vs.similarity_search_with_score(query, k=top_k_large)
    
    print(f"\n总检索结果数: {len(results)}")
    
    print("\n" + "=" * 80)
    print("检索结果分析")
    print("=" * 80)
    
    distances = [score for _, score in results]
    similarities = [distance_to_similarity(d) for d in distances]
    
    print(f"\n【距离分数分布】")
    print(f"  Top5 距离范围: {min(distances[:5]):.4f} ~ {max(distances[:5]):.4f}")
    print(f"  Top5 相似度范围: {min(similarities[:5]):.4f} ~ {max(similarities[:5]):.4f}")
    if len(distances) >= 50:
        print(f"  Top50 距离范围: {min(distances[:50]):.4f} ~ {max(distances[:50]):.4f}")
        print(f"  Top50 相似度范围: {min(similarities[:50]):.4f} ~ {max(similarities[:50]):.4f}")
    if len(distances) >= 200:
        print(f"  Top200 距离范围: {min(distances[:200]):.4f} ~ {max(distances[:200]):.4f}")
        print(f"  Top200 相似度范围: {min(similarities[:200]):.4f} ~ {max(similarities[:200]):.4f}")
    
    print(f"\n【目标文档位置分析】")
    target_docs = []
    for rank, (doc, distance) in enumerate(results, 1):
        content = doc.page_content.lower()
        file_name = doc.metadata.get("file_name", "").lower()
        
        matched_keywords = [kw for kw in target_keywords if kw.lower() in content or kw.lower() in file_name]
        if matched_keywords:
            target_docs.append({
                "rank": rank,
                "distance": distance,
                "similarity": distance_to_similarity(distance),
                "file_name": doc.metadata.get("file_name", "未知"),
                "matched_keywords": matched_keywords,
                "content_preview": doc.page_content[:150].replace('\n', ' ')
            })
    
    if target_docs:
        print(f"\n  找到 {len(target_docs)} 个包含目标关键词的文档:")
        for doc in target_docs[:20]:
            in_top5 = "Top5" if doc["rank"] <= 5 else ""
            in_top10 = "Top10" if doc["rank"] <= 10 else ""
            in_top50 = "Top50" if doc["rank"] <= 50 else ""
            status = in_top5 or in_top10 or in_top50 or f"#{doc['rank']}"
            print(f"\n  [{status}] 排名 #{doc['rank']}")
            print(f"    文件: {doc['file_name']}")
            print(f"    距离: {doc['distance']:.4f}, 相似度: {doc['similarity']:.4f}")
            print(f"    匹配关键词: {doc['matched_keywords']}")
            print(f"    内容预览: {doc['content_preview'][:100]}...")
        
        in_top5 = len([d for d in target_docs if d["rank"] <= 5])
        in_top10 = len([d for d in target_docs if d["rank"] <= 10])
        in_top50 = len([d for d in target_docs if d["rank"] <= 50])
        in_top100 = len([d for d in target_docs if d["rank"] <= 100])
        
        print(f"\n  【目标文档分布统计】")
        print(f"    Top5 中: {in_top5} 个")
        print(f"    Top10 中: {in_top10} 个")
        print(f"    Top50 中: {in_top50} 个")
        print(f"    Top100 中: {in_top100} 个")
        print(f"    Top200 中: {len(target_docs)} 个")
        
        if in_top5 == 0 and len(target_docs) > 0:
            first_target = target_docs[0]
            print(f"\n  [!] 问题: 目标文档不在 Top5 中!")
            print(f"    第一个目标文档排名: #{first_target['rank']}")
            print(f"    与 Top5 最后一个的距离差: {first_target['distance'] - distances[4]:.4f}")
    else:
        print(f"\n  [!] 未找到包含目标关键词的文档!")
    
    print(f"\n" + "=" * 80)
    print(f"Top{top_k_small} 详细内容")
    print("=" * 80)
    
    for rank, (doc, distance) in enumerate(results[:top_k_small], 1):
        sim = distance_to_similarity(distance)
        print(f"\n【#{rank}】距离: {distance:.4f}, 相似度: {sim:.4f}")
        print(f"  文件: {doc.metadata.get('file_name', '未知')}")
        print(f"  内容: {doc.page_content[:200].replace(chr(10), ' ')}...")
    
    print(f"\n" + "=" * 80)
    print(f"文档来源分布 (Top{top_k_large})")
    print("=" * 80)
    
    source_counts = defaultdict(int)
    for doc, _ in results:
        file_name = doc.metadata.get("file_name", "未知")
        source_counts[file_name] += 1
    
    sorted_sources = sorted(source_counts.items(), key=lambda x: -x[1])
    print(f"\n  共涉及 {len(sorted_sources)} 个不同文档:")
    for file_name, count in sorted_sources[:15]:
        print(f"    {file_name}: {count} 个 chunk")
    
    return {
        "query": query,
        "target_keywords": target_keywords,
        "total_results": len(results),
        "target_docs_found": len(target_docs),
        "target_docs_in_top5": len([d for d in target_docs if d["rank"] <= 5]),
        "target_docs_in_top10": len([d for d in target_docs if d["rank"] <= 10]),
        "first_target_rank": target_docs[0]["rank"] if target_docs else None,
        "distance_stats": {
            "top5_min": min(distances[:5]),
            "top5_max": max(distances[:5]),
            "top50_max": max(distances[:50]) if len(distances) >= 50 else None,
        }
    }


def run_multiple_tests():
    """运行多个测试用例"""
    test_cases = [
        {
            "query": "孕妇过期妊娠应该如何处理？需要做哪些检查？",
            "target_keywords": ["过期妊娠", "引产", "Bishop评分"]
        },
        {
            "query": "克罗恩病的诊断标准是什么？",
            "target_keywords": ["克罗恩", "Crohn", "炎症性肠病"]
        },
        {
            "query": "肺炎患者需要做哪些检查？",
            "target_keywords": ["肺炎", "胸片", "X线", "血常规"]
        },
        {
            "query": "糖尿病患者的血糖控制标准",
            "target_keywords": ["糖尿病", "血糖", "胰岛素"]
        },
        {
            "query": "腹痛应该做什么检查？",
            "target_keywords": ["腹痛", "腹部", "B超", "CT"]
        }
    ]
    
    results = []
    for tc in test_cases:
        print("\n\n" + "#" * 80)
        print(f"# 测试用例: {tc['query'][:30]}...")
        print("#" * 80)
        result = analyze_retrieval(tc["query"], tc["target_keywords"])
        results.append(result)
    
    print("\n\n" + "=" * 80)
    print("测试汇总")
    print("=" * 80)
    
    for r in results:
        status = "[OK]" if r["target_docs_in_top5"] > 0 else "[!!]"
        print(f"\n{status} {r['query'][:40]}...")
        print(f"   目标文档: Top5={r['target_docs_in_top5']}, Top10={r['target_docs_in_top10']}, 总计={r['target_docs_found']}")
        if r["first_target_rank"]:
            print(f"   第一个目标文档排名: #{r['first_target_rank']}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="检索诊断分析")
    parser.add_argument("--query", "-q", type=str, help="查询文本")
    parser.add_argument("--keywords", "-k", type=str, nargs="+", help="目标关键词")
    parser.add_argument("--all", "-a", action="store_true", help="运行所有测试用例")
    
    args = parser.parse_args()
    
    if args.all:
        run_multiple_tests()
    elif args.query and args.keywords:
        analyze_retrieval(args.query, args.keywords)
    else:
        analyze_retrieval(
            "孕妇过期妊娠应该如何处理？需要做哪些检查？",
            ["过期妊娠", "引产", "Bishop评分"]
        )
