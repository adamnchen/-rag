"""基于通义千问(Qwen)的结构化切分器。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List

from langchain.schema import Document


@dataclass
class StructuredChunk:
    text: str
    section_path: str
    title: str


class QwenStructuredChunker:
    def __init__(self, llm, target_size: int = 900, max_size: int = 1200):
        self.llm = llm
        self.target_size = target_size
        self.max_size = max_size

    def _clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _build_prompt(self, title: str, text: str) -> str:
        schema = {
            "chunks": [
                {
                    "section_path": "一、.../（一）.../1....（可选）",
                    "chunk_text": "...",
                }
            ]
        }
        return (
            "你是临床路径文档切分助手。请把给定文档切分为语义完整的片段(chunks)。\n"
            "要求：\n"
            f"1) 每个 chunk 尽量接近 {self.target_size} 字符，但不要超过 {self.max_size} 字符。\n"
            "2) 以标题层级为边界切分：优先按 一、二、三、...；其次按 （一）（二）...；再次按 1.2.3 或 （1）（2）...。\n"
            "3) 每个 chunk 必须包含它所属的 section_path（用 / 连接层级）。\n"
            "4) 不要遗漏内容，不要编造内容。\n"
            "5) 仅输出严格 JSON，不要输出 Markdown，不要输出解释。\n"
            "6) JSON 字符串中的换行和引号必须合法转义。\n"
            f"JSON schema 示例：{json.dumps(schema, ensure_ascii=False)}\n\n"
            f"文档标题：{title}\n"
            "文档正文：\n"
            f"{text}\n"
        )

    def _strip_json_fence(self, resp: str) -> str:
        resp = resp.strip()
        if resp.startswith("```"):
            resp = re.sub(r"^```[a-zA-Z]*\n", "", resp)
            resp = resp.rstrip("`").strip()
        return resp

    def _fallback_chunk(self, doc: Document, title: str, raw_text: str) -> List[Document]:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.max_size,
            chunk_overlap=120,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len,
        )
        texts = splitter.split_text(raw_text)
        chunks: List[Document] = []
        for idx, text in enumerate(texts):
            metadata = dict(doc.metadata)
            metadata["chunk_id"] = idx
            metadata["file_name"] = doc.metadata.get("file_name")
            metadata["section_path"] = "全文"
            metadata["split_mode"] = "structured_qwen_fallback"
            page_content = f"【文档】{title}\n【章节】全文\n{text}"
            chunks.append(Document(page_content=page_content, metadata=metadata))
        return chunks

    def chunk(self, doc: Document) -> List[Document]:
        raw_text = self._clean_text(doc.page_content or "")
        if not raw_text:
            return []

        title = doc.metadata.get("file_name") or doc.metadata.get("source") or ""
        prompt = self._build_prompt(title=title, text=raw_text)

        try:
            resp = self.llm.predict(prompt)
            resp = self._strip_json_fence(resp)
            data = json.loads(resp)
        except Exception as e:
            print(f"[WARN] Qwen 结构化解析失败，降级到本地切分: {e}")
            return self._fallback_chunk(doc, title, raw_text)

        raw_chunks = data.get("chunks", [])
        if not isinstance(raw_chunks, list) or not raw_chunks:
            print("[WARN] Qwen 未返回有效 chunks，降级到本地切分")
            return self._fallback_chunk(doc, title, raw_text)

        out: List[Document] = []
        for i, ch in enumerate(raw_chunks):
            if not isinstance(ch, dict):
                continue
            chunk_text = (ch.get("chunk_text") or "").strip()
            if not chunk_text:
                continue
            section_path = (ch.get("section_path") or "全文").strip()

            metadata = dict(doc.metadata)
            metadata["chunk_id"] = i
            metadata["file_name"] = doc.metadata.get("file_name")
            metadata["section_path"] = section_path
            metadata["split_mode"] = "structured_qwen"

            prefixed_text = f"【文档】{title}\n【章节】{section_path}\n{chunk_text}"
            out.append(Document(page_content=prefixed_text, metadata=metadata))

        if not out:
            print("[WARN] Qwen chunks 为空，降级到本地切分")
            return self._fallback_chunk(doc, title, raw_text)

        return out
