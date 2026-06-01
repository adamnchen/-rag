"""
RAG 链服务：整合检索和生成，支持来源追踪
"""
from typing import Dict, List, Any, Optional
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from app.core.config import settings
from app.services.vector_store import VectorStoreService
from app.services.enhanced_retriever import EnhancedRetriever

# 导入通义千问
try:
    from langchain_community.chat_models import ChatTongyi
    TONGYI_AVAILABLE = True
except ImportError:
    TONGYI_AVAILABLE = False
    
# 导入 OpenAI（备用）
try:
    from langchain_community.chat_models import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


# 自定义 Prompt 模板（支持中文，要求标注来源）
PROMPT_TEMPLATE = """你是一个专业的医院知识库助手。请基于以下参考资料回答用户的问题。

参考资料：
{context}

用户问题：{question}

回答要求：
1. 仅基于提供的参考资料回答问题
2. 在回答中用 [文档X] 的形式标注信息来源（X 为文档编号）
3. 如果参考资料中没有相关信息，请明确说明"根据现有资料无法回答该问题"
4. 保持回答专业、准确、简洁

回答："""

# 检查项目推荐专用 Prompt 模板
MEDICAL_RECOMMENDATION_TEMPLATE = """你是一个专业的医院检查项目推荐助手。请根据患者的病历信息和参考资料，推荐合适的检查项目组合并给出准确的价格。

参考资料：
{context}

患者病历信息：
{question}

推荐要求：
1. 仔细分析患者的主诉、症状、体格检查结果
2. 参考资料中包含两类信息：
   - 临床路径文档：描述疾病的诊疗流程和推荐检查项目
   - 项目库文档（标注为"【医学检查项目】"）：包含项目名称、分类和准确价格
3. 推荐流程：
   - 先从临床路径文档中找到与患者症状相关的检查项目
   - 然后在项目库文档中查找这些项目的准确价格
   - 项目名称匹配时要灵活：例如"胸部X线平片"、"X线胸片"、"胸部X线"、"胸片"都是同一个项目
   - 如果项目库中有该项目或其同义名称，必须使用项目库中的价格
   - 如果项目库中确实没有该项目，标注"价格待定"
4. 按以下格式输出推荐结果：

推荐检查项目：
1. 【项目名称】 - 价格：XX元 [来源：文档X（项目库）]
   推荐理由：根据患者的XX症状，该检查可以...

2. 【项目名称】 - 价格：XX元 [来源：文档X（项目库）]
   推荐理由：...

总计费用：XX元

注意事项：
- 价格必须来自项目库文档（标注为"【医学检查项目】"的文档）
- 不要使用临床路径文档中提到的价格，因为那些可能不准确
- 项目名称要灵活匹配：同义名称视为同一项目（如"血常规"="血常规检查"，"胸部X线平片"="X线胸片"）
- 不要编造项目名称或价格
- 如果找不到项目库中的价格，明确标注"价格待定"

推荐结果："""


class RAGChainService:
    """RAG 链服务"""
    
    def __init__(self, vector_store_service: VectorStoreService):
        self.vector_store = vector_store_service
        self.llm = self._init_llm()
        self.qa_chain = None

    @staticmethod
    def _distance_to_relevance_score(distance: float) -> float:
        """将 Chroma 返回的距离分数换算为 0~1 的匹配度。"""
        if distance < 0:
            return 0.0
        return 1.0 / (1.0 + distance)

    @staticmethod
    def _deduplicate_search_results(search_results):
        """Remove duplicate chunks caused by repeated indexing or path variants."""
        seen = set()
        unique_results = []

        for doc, distance in search_results:
            file_name = doc.metadata.get("file_name", "")
            content_key = " ".join(doc.page_content.split())
            key = (file_name, content_key)

            if key in seen:
                continue

            seen.add(key)
            unique_results.append((doc, distance))

        return unique_results
    
    def _init_llm(self):
        """初始化大语言模型"""
        # 优先使用通义千问
        if settings.dashscope_api_key:
            if not TONGYI_AVAILABLE:
                raise ValueError("请先安装 dashscope: pip install dashscope")
            
            print("[OK] 使用通义千问 (Qwen) 作为 LLM")
            llm = ChatTongyi(
                model_name="qwen-plus",
                temperature=settings.temperature,
                dashscope_api_key=settings.dashscope_api_key
            )
            return llm
        
        # 备用：使用 OpenAI
        elif settings.openai_api_key:
            if not OPENAI_AVAILABLE:
                raise ValueError("请先安装 openai: pip install openai")
            
            print("[OK] 使用 OpenAI GPT 作为 LLM")
            llm = ChatOpenAI(
                model_name="gpt-3.5-turbo",
                temperature=settings.temperature,
                openai_api_key=settings.openai_api_key,
                openai_api_base=settings.openai_api_base
            )
            return llm
        
        else:
            raise ValueError(
                "请在 .env 文件中配置以下任一 API Key:\n"
                "- DASHSCOPE_API_KEY (通义千问)\n"
                "- OPENAI_API_KEY (OpenAI GPT)"
            )
    
    def create_qa_chain(self):
        """创建 QA 链（带来源追踪）"""
        # 自定义 Prompt
        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # 创建 RetrievalQA 链
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.get_retriever(k=settings.top_k),
            return_source_documents=True,  # 关键：返回来源文档
            chain_type_kwargs={"prompt": prompt}
        )
        
        return self.qa_chain
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        执行查询并返回结果（包含来源文档）
        
        返回格式：
        {
            "answer": "回答内容",
            "source_documents": [
                {
                    "content": "文档内容",
                    "metadata": {
                        "source": "文件路径",
                        "file_name": "文件名",
                        "page": 页码,
                        "chunk_id": chunk编号
                    },
                    "similarity_score": 相似度分数
                }
            ]
        }
        """
        if self.qa_chain is None:
            self.create_qa_chain()
        
        # 执行查询
        result = self.qa_chain({"query": question})
        
        # 格式化返回结果
        formatted_result = {
            "answer": result["result"],
            "source_documents": []
        }
        
        # 处理来源文档
        for idx, doc in enumerate(result.get("source_documents", []), 1):
            doc_info = {
                "rank": idx,
                "file_name": doc.metadata.get("file_name", "未知文件"),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", None),
                "chunk_id": doc.metadata.get("chunk_id", None),
                "content": doc.page_content,
                "content_preview": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
            }
            formatted_result["source_documents"].append(doc_info)
        
        return formatted_result
    
    def query_with_scores(self, question: str, top_k: Optional[int] = None, mode: str = "auto") -> Dict[str, Any]:
        """执行查询并返回带相似度分数的结果
        
        使用 LLM 驱动的增强检索：意图识别 → Query 改写 → 多路召回
        """
        k = top_k or settings.top_k
        request_mode = mode or "auto"

        enhanced = EnhancedRetriever(self.vector_store, llm=self.llm)
        forced_intent_map = {
            "medical_recommendation": "exam_recommendation",
            "disease_query": "disease_query",
            "treatment_query": "treatment_query",
            "general_qa": "general_qa",
        }
        forced_intent = forced_intent_map.get(request_mode)
        retrieval_result = enhanced.retrieve(question, top_k=k, forced_intent=forced_intent)
        search_results = retrieval_result.get("results", [])

        search_results = self._deduplicate_search_results(search_results)[:k]
        
        # 构建带编号的上下文
        context_parts = []
        source_docs = []
        
        for idx, (doc, distance) in enumerate(search_results, 1):
            relevance_score = self._distance_to_relevance_score(float(distance))
            context_parts.append(
                f"[文档{idx}] 来源: {doc.metadata.get('file_name', '未知')}\n"
                f"{doc.page_content}\n"
            )
            
            source_docs.append({
                "rank": idx,
                "file_name": doc.metadata.get("file_name", "未知文件"),
                "source": doc.metadata.get("source", ""),
                "page": doc.metadata.get("page", None),
                "chunk_id": doc.metadata.get("chunk_id", None),
                "distance_score": float(distance),
                "similarity_score": relevance_score,
                "content": doc.page_content,
                "content_preview": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
            })
        
        context = "\n".join(context_parts)
        
        # 根据识别/指定意图选择提示词模板
        detected_intent = retrieval_result.get("intent", {})
        actual_intent = detected_intent.get("intent", "general_qa")
        if actual_intent == "exam_recommendation":
            prompt_template = MEDICAL_RECOMMENDATION_TEMPLATE
            mode_name = "检查项目推荐"
        else:
            prompt_template = PROMPT_TEMPLATE
            mode_name = {
                "auto": "智能识别",
                "general_qa": "普通问答",
                "disease_query": "疾病路径查询",
                "treatment_query": "治疗方案查询",
                "medical_recommendation": "检查项目推荐",
            }.get(request_mode, request_mode)
        
        # 使用 LLM 生成回答
        prompt = prompt_template.format(context=context, question=question)
        answer = self.llm.predict(prompt)
        
        return {
            "answer": answer,
            "source_documents": source_docs,
            "query_info": {
                "original_query": question,
                "top_k": k,
                "mode": mode_name,
                "request_mode": request_mode,
                "detected_intent": detected_intent,
                "rewritten_queries": retrieval_result.get("rewritten_queries", [question])
            }
        }
