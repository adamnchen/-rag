"""
增强检索服务：LLM 驱动的 Query 改写 + 意图识别 + 多路召回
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
    """LLM 驱动的增强检索器"""

    def __init__(self, vector_store_service, llm=None):
        self.vector_store = vector_store_service
        self.llm = llm

    def _parse_json_response(self, text: str) -> Optional[dict]:
        """从 LLM 响应中提取 JSON"""
        text = text.strip()
        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # 尝试提取 ```json ... ``` 块
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass
        # 尝试提取第一个 { ... }
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        return None

    def rewrite_query(self, query: str) -> List[str]:
        """
        LLM 驱动的 Query 改写，生成多路检索 query。
        LLM 不可用时降级为原始 query。
        """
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
            print(f"[EnhancedRetriever] Query 改写 LLM 调用失败: {e}")

        return queries

    def detect_intent(self, query: str) -> Dict[str, Any]:
        """
        LLM 驱动的意图识别。
        LLM 不可用时降级为 general_qa。
        """
        default = {"intent": "general_qa", "confidence": 0.5, "reasoning": "LLM 不可用，使用默认意图"}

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
            print(f"[EnhancedRetriever] 意图识别 LLM 调用失败: {e}")

        return default

    def multi_route_retrieve(
        self,
        query: str,
        top_k: int = 10,
        distance_threshold: float = 1.3,
        queries: Optional[List[str]] = None
    ) -> List[Tuple[Document, float]]:
        """
        多路召回：用改写后的多个 query 分别检索，合并去重排序。
        """
        queries = queries or self.rewrite_query(query)
        print(f"[EnhancedRetriever] 多路召回 queries: {queries}")

        all_results = []
        seen_contents = set()

        for q in queries:
            results = self.vector_store.similarity_search_with_score(q, k=top_k * 3)
            for doc, distance in results:
                content_key = " ".join(doc.page_content.split())[:300]
                if content_key in seen_contents:
                    continue
                seen_contents.add(content_key)
                if distance <= distance_threshold:
                    all_results.append((doc, distance))

        all_results.sort(key=lambda x: x[1])
        return all_results[:top_k]

    def retrieve(self, query: str, top_k: int = 10, forced_intent: Optional[str] = None) -> Dict[str, Any]:
        """
        完整增强检索流程：意图识别/强制意图 → Query 改写 → 多路召回
        """
        # 1. 意图识别或使用外部强制意图
        if forced_intent and forced_intent != "auto":
            intent_result = {
                "intent": forced_intent,
                "confidence": 1.0,
                "reasoning": "用户或前端高级设置强制指定模式"
            }
        else:
            intent_result = self.detect_intent(query)
        intent = intent_result.get("intent", "general_qa")

        # 2. Query 改写
        rewritten_queries = self.rewrite_query(query)

        # 3. 根据意图选择检索策略
        if intent == "symptom_consultation":
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.3, queries=rewritten_queries)

        elif intent == "disease_query":
            results = self.multi_route_retrieve(query, top_k=top_k, distance_threshold=1.0, queries=rewritten_queries)

        elif intent == "exam_recommendation":
            item_results = self._retrieve_with_queries(
                rewritten_queries,
                top_k=top_k,
                filter_dict={"doc_type": "medical_item"},
                distance_threshold=1.3
            )
            clinical_results = self._retrieve_with_queries(
                rewritten_queries,
                top_k=top_k,
                filter_dict={"doc_type": {"$ne": "medical_item"}},
                distance_threshold=1.0
            )
            # 项目库在前，临床路径在后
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
        self,
        queries: List[str],
        top_k: int,
        filter_dict: Optional[dict] = None,
        distance_threshold: float = 1.2
    ) -> List[Tuple[Document, float]]:
        """用多个 query 检索并合并"""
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
        self,
        results: List[Tuple[Document, float]],
        top_k: int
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
