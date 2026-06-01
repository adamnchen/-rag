"""
文档处理服务：负责文档加载、切分和向量化
"""
import os
from typing import List, Optional
from langchain_community.document_loaders import (
    PyPDFLoader,
    DirectoryLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from app.core.config import settings


class DocumentProcessor:
    """文档处理器"""

    def __init__(self, llm=None):
        self.llm = llm
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len,
        )
    
    def load_documents_from_directory(self, directory_path: str = None) -> List[Document]:
        """从目录加载所有文档

        说明：
        - .docx 直接加载
        - .doc 优先使用“同名同目录”的 .docx（若存在），否则尝试用 Word(COM) 转为 .docx 再加载
        """
        if directory_path is None:
            directory_path = settings.documents_path

        documents: List[Document] = []

        # 1) PDF
        pdf_loader = DirectoryLoader(
            directory_path,
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
            show_progress=True,
        )
        documents.extend(pdf_loader.load())

        # 2) DOCX
        docx_loader = DirectoryLoader(
            directory_path,
            glob="**/*.docx",
            loader_cls=Docx2txtLoader,
            show_progress=True,
            silent_errors=True,
        )
        documents.extend(docx_loader.load())

        # 3) DOC（用同名同目录 docx 兜底，否则 Word 转换）
        doc_paths: List[str] = []
        for root, _, files in os.walk(directory_path):
            for name in files:
                if not name.lower().endswith(".doc"):
                    continue
                # 排除 .docx
                if name.lower().endswith(".docx"):
                    continue
                doc_paths.append(os.path.join(root, name))

        # 对每个 .doc：若存在同名 .docx 则直接加载 .docx，否则尝试转换
        for doc_path in doc_paths:
            docx_path = os.path.splitext(doc_path)[0] + ".docx"
            if os.path.exists(docx_path):
                try:
                    documents.extend(Docx2txtLoader(docx_path).load())
                except Exception:
                    pass
                continue

            # 尝试转换后再加载
            converted_docx = self._convert_doc_to_docx(doc_path)
            if converted_docx and os.path.exists(converted_docx):
                try:
                    documents.extend(Docx2txtLoader(converted_docx).load())
                except Exception:
                    pass

        # 4) TXT（指定UTF-8编码）
        from functools import partial
        txt_loader = DirectoryLoader(
            directory_path,
            glob="**/*.txt",
            loader_cls=partial(TextLoader, encoding='utf-8'),
            show_progress=True,
            silent_errors=True,
        )
        documents.extend(txt_loader.load())

        print(f"[OK] 成功加载 {len(documents)} 个文档")
        return documents

    def _convert_doc_to_docx(self, doc_path: str) -> Optional[str]:
        """将 .doc 转为同目录同名 .docx，返回生成的 docx 路径。"""
        try:
            import win32com.client
        except Exception:
            return None

        docx_path = os.path.splitext(doc_path)[0] + ".docx"

        word = None
        doc = None
        try:
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            doc = word.Documents.Open(doc_path)
            doc.SaveAs2(docx_path, FileFormat=16)
            doc.Close()
            return docx_path
        except Exception:
            try:
                if doc is not None:
                    doc.Close()
            except Exception:
                pass
            return None
        finally:
            try:
                if word is not None:
                    word.Quit()
            except Exception:
                pass
    
    def load_single_file(self, file_path: str) -> List[Document]:
        """加载单个文件"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.pdf':
            loader = PyPDFLoader(file_path)
        elif ext == '.docx':
            loader = Docx2txtLoader(file_path)
        elif ext == '.txt':
            loader = TextLoader(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        return loader.load()
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """切分文档为小块"""
        # structured_qwen 模式：使用千问进行结构化切分
        if settings.split_mode == "structured_qwen":
            if self.llm is None:
                raise ValueError("split_mode=structured_qwen 需要传入 llm")

            from app.services.structured_chunker import QwenStructuredChunker

            chunker = QwenStructuredChunker(
                llm=self.llm,
                target_size=settings.qwen_structured_chunk_target,
                max_size=settings.qwen_structured_chunk_max,
            )

            all_chunks: List[Document] = []
            for doc in documents:
                # 确保 file_name 元数据存在
                if "source" in doc.metadata and "file_name" not in doc.metadata:
                    doc.metadata["file_name"] = os.path.basename(doc.metadata["source"])
                all_chunks.extend(chunker.chunk(doc))

            # 为所有 chunk 重新编号（全局 chunk_id）
            for i, chunk in enumerate(all_chunks):
                chunk.metadata["global_chunk_id"] = i

            print(f"[OK] 文档切分完成（structured_qwen），共 {len(all_chunks)} 个片段")
            return all_chunks

        # 默认 basic 模式：字符递归切分
        chunks = self.text_splitter.split_documents(documents)

        # 为每个 chunk 添加额外的元数据
        for i, chunk in enumerate(chunks):
            chunk.metadata['chunk_id'] = i
            # 提取文件名
            if 'source' in chunk.metadata:
                chunk.metadata['file_name'] = os.path.basename(chunk.metadata['source'])
            chunk.metadata['split_mode'] = 'basic'

        print(f"[OK] 文档切分完成，共 {len(chunks)} 个片段")
        return chunks
    
    def process_documents(self, directory_path: str = None) -> List[Document]:
        """完整的文档处理流程：加载 + 切分"""
        documents = self.load_documents_from_directory(directory_path)
        chunks = self.split_documents(documents)
        return chunks
