"""
增强检索服务：LLM 驱动的 Query 改写 + 意图识别 + 多路召回 + BM25 + Reranker
"""
from typing import List, Tuple, Dict, Any, Optional
from langchain.schema import Document
from app.core.config import settings
import json
import re


QUERY_REWRITE_PROMPT = """你是医学检索查询改写专家。你的任务是将用户的输入改写为多个适合检索临床路径文档的查询。

用户输入: {query}

请严格按以下 JSON 格式输出，不要输出其他内容：
{{
  "medical_term_query": "将口语转换为标准医学术语的查询",
  "symptom_query": "提取核心症状和体征关键词的查询",
  "disease_query": "推测最可能的2-3个疾病名称，空格分隔"
}}

改写要求：
- medical_term_query: 把口语替换为医学术语（如"肚子疼"→"腹痛"，"发烧"→"发热"，"怀孕"→"妊娠"）
- symptom_query: 只保留症状、体征、时间等关键医学信息
- disease_query: 根据症状推测最可能的疾病，用标准疾病名称"""


INTENT_DETECTION_PROMPT = """你是医学意图识别专家。请判断用户查询的意图类型。

用户输入: {query}

意图类型（只能选一个）：
- symptom_consultation: 用户在描述症状，想知道可能是什么病或该怎么办
- disease_query: 用户在问某个具体疾病的信息（诊断标准、临床表现、病因等）
- exam_recommendation: 用户在问需要做什么检查/化验
- treatment_query: 用户在问治疗方案/用药
- general_qa: 其他通用医学问题

请严格按以下 JSON 格式输出，不要输出其他内容：
{{
  "intent": "意图类型",
  "confidence": 0.9,
  "reasoning": "一句话解释判断依据"
}}"""


class EnhancedRetriever:
    """LLM 驱动的增强检索器 + BM25 + Reranker"""

    def __init__(self, vector_store_service, llm=None, bm25_retriever=None, reranker=None):
        self.vector_store = vector_store_service
        self.llm = llm
        self.bm25_retriever = bm25_retriever
        self.reranker = reranker
        
        self.use_bm25 = getattr(settings, 'use_bm25', True)
        self.use_reranker = getattr(settings, 'use_reranker', True)
        self.bm25_weight = getattr(settings, 'bm25_weight', 0.3)
        self.vector_weight = getattr(settings, 'vector_weight', 0.7)

    def _parse_json_response(self, text: str) -> Optional[dict]:
        """从 LLM 响应中提取 JSON"""
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return None

    def rewrite_query(self, query: str) -> List[str]:
        """LLM 驱动的 Query 改写"""
        queries = [query]
        if self.llm is None:
            return queries

        prompt = QUERY_REWRITE_PROMPT.format(query=query)
        try:
            response = self.llm.predict(prompt)
            parsed = self._parse_json_response(response)
            if parsed:
                for key in ("medical_term_query", "symptom_query", "disease_query"):
                    val = parsed.get(key, "").strip()
                    if val and val != query:
                        queries.append(val)
        except Exception as e:
            print(f"[EnhancedRetriever] Query 改写失败: {e}")
        return queries

    def detect_intent(self, query: str) -> Dict[str, Any]:
        """LLM 驱动的意图识别"""
        default = {"intent": "general_qa", "confidence": 0.5, "reasoning": "LLM 不可用"}
        if self.llm is None:
            return default

        prompt = INTENT_DETECTION_PROMPT.format(query=query)
        try:
            response = self.llm.predict(prompt)
            parsed = self._parse_json_response(response)
            if parsed and "intent" in parsed:
                valid_intents = {"symptom_consultation", "disease_query", "exam_recommendation", "treatment_query", "general_qa"}
                if parsed["intent"] in valid_intents:
                    return parsed
        except Exception as e:
            print(f"[EnhancedRetriever] 意图识别失败: {e}")
        return default

    def _hybrid_search(
        self,
        query: str,
        top_k: int = 50,
        distance_threshold: float = 1.3
    ) -> List[Tuple[Document, float]]:
        """混合检索：向量 + BM25"""
        vector_results = self.vector_store.similarity_search_with_score(query, k=top_k)
        
        if not self.use_bm25 or not self.bm25_retriever:
            filtered = [(doc, dist) for doc, dist in vector_results if dist <= distance_threshold]
            return filtered[:top_k]
        
        bm25_results = self.bm25_retriever.search(query, top_k=top_k)
        return self._fuse_results(vector_results, bm25_results, top_k, distance_threshold)
    
    def _fuse_results(
        self,
        vector_results: List[Tuple[Document, float]],
        bm25_results: List[Tuple[Document, float]],
        top_k: int,
        distance_threshold: float
    ) -> List[Tuple[Document, float]]:
        """融合向量和 BM25 结果"""
        doc_scores = {}
        
        max_vector_dist = max([dist for _, dist in vector_results], default=1.0)
        for doc, dist in vector_results:
            if dist > distance_threshold:
                continue
            content_key = " ".join(doc.page_content.split())[:300]
            vector_score = 1.0 - (dist / max_vector_dist) if max_vector_dist > 0 else 1.0
            doc_scores[content_key] = {
                'doc': doc,
                'vector_score': vector_score,
                'bm25_score': 0.0
            }
        
        max_bm25_score = max([score for _, score in bm25_results], default=1.0)
        for doc, score in bm25_results:
            content_key = " ".join(doc.page_content.split())[:300]
            bm25_score = score / max_bm25_score if max_bm25_score > 0 else 0.0
            
            if content_key in doc_scores:
                doc_scores[content_key]['bm25_score'] = bm25_score
            else:
                doc_scores[content_key] = {
                    'doc': doc,
                    'vector_score': 0.0,
                    'bm25_score': bm25_score
                }
        
        fused_results = []
        for content_key, scores in doc_scores.items():
            final_score = (
                self.vector_weight * scores['vector_score'] +
                self.bm25_weight * scores['bm25_score']
            )
            fused_results.append((scores['doc'], final_score))
        
        fused_results.sort(key=lambda x: x[1], reverse=True)
        return fused_results[:top_k]

    def multi_route_retrieve(
        self,
        query: str,
        top_k: int = 10,
        distance_threshold: float = 1.3,
        queries: Optional[List[str]] = None
    ) -> List[Tuple[Document, float]]:
        """多路召回 + 混合检索 + Reranker"""
        queries = queries or self.rewrite_query(query)
        print(f"[EnhancedRetriever] 多路召回 queries: {queries}")

        all_results = []
        seen_contents = set()

        recall_k = top_k * 5 if (self.use_reranker and self.reranker) else top_k * 3

        for q in queries:
            if self.use_bm25 and self.bm25_retriever:
                results = self._hybrid_search(q, top_k=recall_k, distance_threshold=distance_threshold)
            else:
                results = self.vector_store.similarity_search_with_score(q, k=recall_k)
                results = [(doc, dist) for doc, dist in results if dist <= distance_threshold]
            
            for doc, score in results:
                content_key = " ".join(doc.page_content.split())[:300]
                if content_key in seen_contents:
                    continue
                seen_contents.add(content_key)
                all_results.append((doc, score))

        if self.use_reranker and self.reranker and self.reranker.is_available():
            print(f"[EnhancedRetriever] Reranker 精排，候选数: {len(all_results)}")
            all_results = self.reranker.rerank(query, all_results, top_k=top_k)
        else:
            all_results.sort(key=lambda x: x[1], reverse=True if self.use_bm25 else False)
            all_results = all_results[:top_k]
        
        return all_results

    def retrieve(self, query: str, top_k: int = 10, forced_intent: Optional[str] = None) -> Dict[str, Any]:
        """完整检索流程"""
        if forced_intent and forced_intent != "auto":
            intent_result = {
                "intent": forced_intent,
                "confidence": 1.0,
                "reasoning": "强制指定模式"
            }
        else:
            intent_result = self.detect_intent(query)
        intent = intent_result.get("intent", "general_qa")

        rewritten_queries = self.rewrite_query(query)

        if intent == "symptom_consultation":
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.3, queries=rewritten_queries)
        elif intent == "disease_query":
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.0, queries=rewritten_queries)
        elif intent == "exam_recommendation":
            item_results = self._retrieve_with_queries(
                rewritten_queries, top_k=top_k,
                filter_dict={"doc_type": "medical_item"}, distance_threshold=1.3
            )
            clinical_results = self._retrieve_with_queries(
                rewritten_queries, top_k=top_k,
                filter_dict={"doc_type": {"$ne": "medical_item"}}, distance_threshold=1.0
            )
            results = self._merge_and_dedup(item_results + clinical_results, top_k)
        elif intent == "treatment_query":
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.1, queries=rewritten_queries)
        else:
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.2, queries=rewritten_queries)

        return {
            "original_query": query,
            "rewritten_queries": rewritten_queries,
            "intent": intent_result,
            "results": results,
        }

    def _retrieve_with_queries(
        self, queries: List[str], top_k: int,
        filter_dict: Optional[dict] = None, distance_threshold: float = 1.2
    ) -> List[Tuple[Document, float]]:
        """多 query 检索"""
        all_results = []
        seen = set()

        for q in queries:
            if filter_dict:
                results = self.vector_store.similarity_search_with_score(q, k=top_k * 2, filter_dict=filter_dict)
            else:
                results = self.vector_store.similarity_search_with_score(q, k=top_k * 2)

            for doc, dist in results:
                content_key = " ".join(doc.page_content.split())[:300]
                if content_key not in seen and dist <= distance_threshold:
                    seen.add(content_key)
                    all_results.append((doc, dist))

        all_results.sort(key=lambda x: x[1])
        return all_results[:top_k]

    def _merge_and_dedup(
        self, results: List[Tuple[Document, float]], top_k: int
    ) -> List[Tuple[Document, float]]:
        """合并去重"""
        seen = set()
        deduped = []
        for doc, dist in results:
            content_key = " ".join(doc.page_content.split())[:300]
            if content_key not in seen:
                seen.add(content_key)
                deduped.append((doc, dist))
        return deduped[:top_k]
