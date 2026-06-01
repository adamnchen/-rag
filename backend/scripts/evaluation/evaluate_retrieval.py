"""
RAG检索评估工具：Hit@K 和 MRR (Mean Reciprocal Rank)

Hit@K: 在Top-K结果中是否命中正确答案（命中率）
MRR: 正确答案的平均倒数排名（排名质量）

使用方法：
1. 准备测试样本文件 test_samples.json
2. 运行评估: python evaluate_retrieval.py
3. 查看评估报告
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple
import json
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.services.vector_store import VectorStoreService
from app.services.enhanced_retriever import EnhancedRetriever
from app.core.config import settings


class RetrievalEvaluator:
    """检索评估器"""
    
    def __init__(self, vector_store_service, enhanced_retriever=None):
        self.vector_store = vector_store_service
        self.retriever = enhanced_retriever
        
    def calculate_hit_at_k(
        self, 
        test_samples: List[Dict[str, Any]], 
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[int, float]:
        """
        计算Hit@K指标
        
        Args:
            test_samples: 测试样本列表，每个样本包含 {query, relevant_docs}
            k_values: 要计算的K值列表
            
        Returns:
            {k: hit_rate} 字典
        """
        hit_counts = {k: 0 for k in k_values}
        total = len(test_samples)
        
        print(f"\n{'='*60}")
        print(f"开始计算 Hit@K 指标 (共 {total} 个测试样本)")
        print(f"{'='*60}\n")
        
        for idx, sample in enumerate(test_samples, 1):
            query = sample['query']
            relevant_docs = set(sample['relevant_docs'])  # 正确答案的文档ID集合
            
            print(f"[{idx}/{total}] 查询: {query[:50]}...")
            
            # 执行检索
            if self.retriever:
                result = self.retriever.retrieve(query, top_k=max(k_values))
                retrieved_docs = result['results']
            else:
                retrieved_docs = self.vector_store.similarity_search_with_score(
                    query, k=max(k_values)
                )
            
            # 提取检索到的文档信息（使用多个字段进行模糊匹配）
            retrieved_info = []
            for doc, score in retrieved_docs:
                # 收集所有可能用于匹配的字段
                source = doc.metadata.get('source', '')
                file_name = doc.metadata.get('file_name', '')
                item_name = doc.metadata.get('item_name', '')
                content = doc.page_content[:200]  # 内容前200字符
                
                retrieved_info.append({
                    'source': source,
                    'file_name': file_name,
                    'item_name': item_name,
                    'content': content
                })
            
            print(f"  检索到 {len(retrieved_info)} 个文档")
            
            # 计算每个K值的命中情况（使用模糊匹配）
            for k in k_values:
                top_k_info = retrieved_info[:k]
                hit = False
                
                # 检查是否有任何相关文档关键词出现在检索结果中
                for relevant_keyword in relevant_docs:
                    for doc_info in top_k_info:
                        # 在多个字段中查找关键词
                        if (relevant_keyword in doc_info['source'] or
                            relevant_keyword in doc_info['file_name'] or
                            relevant_keyword in doc_info['item_name'] or
                            relevant_keyword in doc_info['content']):
                            hit = True
                            break
                    if hit:
                        break
                
                if hit:
                    hit_counts[k] += 1
                    if k == 5:
                        print(f"  [OK] Hit@{k}: 命中")
        
        # 计算命中率
        hit_rates = {k: hit_counts[k] / total for k in k_values}
        
        print(f"\n{'='*60}")
        print("Hit@K 结果:")
        print(f"{'='*60}")
        for k in k_values:
            rate = hit_rates[k]
            status = "[OK] 优秀" if rate >= 0.8 else "[WARN] 需优化" if rate >= 0.7 else "[BAD] 较差"
            print(f"Hit@{k:2d}: {rate:.3f} ({hit_counts[k]}/{total}) {status}")
        
        return hit_rates
    
    def calculate_mrr(
        self, 
        test_samples: List[Dict[str, Any]], 
        max_k: int = 10
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """
        计算MRR (Mean Reciprocal Rank) 指标
        
        Args:
            test_samples: 测试样本列表
            max_k: 最大检索数量
            
        Returns:
            (mrr_score, detailed_results)
        """
        reciprocal_ranks = []
        detailed_results = []
        total = len(test_samples)
        
        print(f"\n{'='*60}")
        print(f"开始计算 MRR 指标 (共 {total} 个测试样本)")
        print(f"{'='*60}\n")
        
        for idx, sample in enumerate(test_samples, 1):
            query = sample['query']
            relevant_docs = set(sample['relevant_docs'])
            
            print(f"[{idx}/{total}] 查询: {query[:50]}...")
            
            # 执行检索
            if self.retriever:
                result = self.retriever.retrieve(query, top_k=max_k)
                retrieved_docs = result['results']
            else:
                retrieved_docs = self.vector_store.similarity_search_with_score(
                    query, k=max_k
                )
            
            # 找到第一个正确答案的排名
            rank = None
            for position, (doc, score) in enumerate(retrieved_docs, 1):
                source = doc.metadata.get('source', '')
                file_name = doc.metadata.get('file_name', '')
                item_name = doc.metadata.get('item_name', '')
                content = doc.page_content[:200]
                matched = any(
                    relevant_keyword in source or
                    relevant_keyword in file_name or
                    relevant_keyword in item_name or
                    relevant_keyword in content
                    for relevant_keyword in relevant_docs
                )
                if matched:
                    rank = position
                    break
            
            # 计算倒数排名
            if rank:
                rr = 1.0 / rank
                reciprocal_ranks.append(rr)
                print(f"  [OK] 排名: {rank}, RR: {rr:.3f}")
            else:
                reciprocal_ranks.append(0.0)
                print(f"  [BAD] 未找到正确答案")
            
            detailed_results.append({
                'query': query,
                'rank': rank,
                'reciprocal_rank': reciprocal_ranks[-1],
                'retrieved_count': len(retrieved_docs)
            })
        
        # 计算平均倒数排名
        mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
        
        print(f"\n{'='*60}")
        print("MRR 结果:")
        print(f"{'='*60}")
        print(f"MRR: {mrr:.3f}")
        
        if mrr >= 0.7:
            print("状态: [OK] 优秀 - 正确内容排名靠前")
        elif mrr >= 0.5:
            print("状态: [WARN] 一般 - 考虑优化Rerank")
        else:
            print("状态: [BAD] 较差 - 需要优化检索策略")
        
        return mrr, detailed_results
    
    def evaluate(
        self, 
        test_samples: List[Dict[str, Any]], 
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, Any]:
        """
        完整评估：同时计算Hit@K和MRR
        
        Args:
            test_samples: 测试样本
            k_values: Hit@K的K值列表
            
        Returns:
            完整评估报告
        """
        print(f"\n{'#'*60}")
        print(f"# RAG检索评估 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"# 测试样本数: {len(test_samples)}")
        print(f"{'#'*60}\n")
        
        # 计算Hit@K
        hit_rates = self.calculate_hit_at_k(test_samples, k_values)
        
        # 计算MRR
        mrr, mrr_details = self.calculate_mrr(test_samples, max_k=max(k_values))
        
        # 生成评估报告
        report = {
            'timestamp': datetime.now().isoformat(),
            'total_samples': len(test_samples),
            'metrics': {
                'hit_at_k': hit_rates,
                'mrr': mrr
            },
            'mrr_details': mrr_details,
            'interpretation': self._interpret_results(hit_rates, mrr)
        }
        
        # 打印解读
        print(f"\n{'='*60}")
        print("评估解读:")
        print(f"{'='*60}")
        for line in report['interpretation']:
            print(f"  {line}")
        
        return report
    
    def _interpret_results(self, hit_rates: Dict[int, float], mrr: float) -> List[str]:
        """解读评估结果"""
        interpretation = []
        
        # Hit@5 解读
        hit5 = hit_rates.get(5, 0)
        if hit5 < 0.7:
            interpretation.append(
                f"[WARN] Hit@5={hit5:.3f} 低于0.7，检索层有问题"
            )
            interpretation.append(
                "  建议: 考虑换Embedding模型或优化Chunking策略"
            )
        elif hit5 >= 0.8:
            interpretation.append(
                f"[OK] Hit@5={hit5:.3f} 高于0.8，检索层表现良好"
            )
            interpretation.append(
                "  如果答案质量仍不好，问题可能在生成层"
            )
        else:
            interpretation.append(
                f"[MID] Hit@5={hit5:.3f} 在0.7-0.8之间，检索层基本可用"
            )
        
        # MRR 解读
        if mrr < 0.5:
            interpretation.append(
                f"[WARN] MRR={mrr:.3f} 低于0.5，Rerank效果不够好"
            )
            interpretation.append(
                "  建议: 正确内容召回了但没排到前面，需要优化排序"
            )
        elif mrr >= 0.7:
            interpretation.append(
                f"[OK] MRR={mrr:.3f} 高于0.7，排序质量优秀"
            )
        else:
            interpretation.append(
                f"[MID] MRR={mrr:.3f} 在0.5-0.7之间，排序质量一般"
            )
        
        return interpretation


def load_test_samples(file_path: str) -> List[Dict[str, Any]]:
    """
    加载测试样本
    
    样本格式:
    [
        {
            "query": "怀孕都42周了还没生怎么办？",
            "relevant_docs": ["过期妊娠临床路径.txt", "妊娠相关文档ID"]
        },
        ...
    ]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_report(report: Dict[str, Any], output_path: str):
    """保存评估报告"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n评估报告已保存到: {output_path}")


def main():
    """主函数"""
    # 配置路径
    test_samples_path = project_root / "scripts" / "evaluation" / "test_samples.json"
    output_dir = project_root / "scripts" / "evaluation" / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 检查测试样本文件
    if not test_samples_path.exists():
        print(f"错误: 测试样本文件不存在: {test_samples_path}")
        print("\n请先创建测试样本文件，格式参考:")
        print("""
[
    {
        "query": "怀孕都42周了还没生怎么办？",
        "relevant_docs": ["过期妊娠临床路径.txt"]
    }
]
        """)
        return
    
    # 加载测试样本
    print("加载测试样本...")
    test_samples = load_test_samples(str(test_samples_path))
    print(f"已加载 {len(test_samples)} 个测试样本")
    
    # 初始化向量数据库
    print("\n初始化向量数据库...")
    vector_store_service = VectorStoreService()
    vector_store_service.load_vectorstore()
    
    # 初始化增强检索器（可选）
    try:
        from langchain_community.chat_models import ChatTongyi
        llm = ChatTongyi(
            model_name="qwen-plus",
            temperature=0,
            dashscope_api_key=settings.dashscope_api_key,
        ) if settings.dashscope_api_key else None
        retriever = EnhancedRetriever(vector_store_service, llm=llm)
        print("已启用增强检索器")
    except Exception as e:
        print(f"增强检索器初始化失败，使用基础检索: {e}")
        retriever = None
    
    # 创建评估器
    evaluator = RetrievalEvaluator(vector_store_service, retriever)
    
    # 执行评估
    report = evaluator.evaluate(test_samples, k_values=[1, 3, 5, 10])
    
    # 保存报告
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = output_dir / f"evaluation_report_{timestamp}.json"
    save_report(report, str(report_path))
    
    print(f"\n{'='*60}")
    print("评估完成!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
