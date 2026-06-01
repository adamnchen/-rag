"""把手动录入病历和检查项目样例追加到现有向量库。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.services.vector_store import VectorStoreService


SAMPLES_DIR = Path("data/documents/manual_samples")


def load_manual_samples():
    docs = []
    for path in sorted(SAMPLES_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        content = f"【文档】手动录入病历和检查项目样例/{path.name}\n【章节】病例与推荐检查项目\n{text}"
        docs.append(Document(
            page_content=content,
            metadata={
                "source": str(path),
                "file_name": path.name,
                "section_path": "病例与推荐检查项目",
                "split_mode": "manual_sample",
                "doc_type": "manual_medical_record_sample",
            },
        ))
    return docs


def main():
    docs = load_manual_samples()
    print(f"加载手动样例文档数: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "；", ";", "，", ",", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["global_chunk_id"] = f"manual_{idx}"

    print(f"生成手动样例 chunk 数: {len(chunks)}")
    for chunk in chunks:
        print("-", chunk.metadata.get("file_name"), len(chunk.page_content))

    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    vector_store.add_documents(chunks)
    print("[OK] 手动录入样例已追加到向量库")


if __name__ == "__main__":
    main()
