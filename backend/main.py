"""
主应用入口：使用 LangServe 暴露 RAG API
"""
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import os
import shutil

from langserve import add_routes
from app.core.config import settings
from app.services.document_processor import DocumentProcessor
from app.services.vector_store import VectorStoreService
from app.services.rag_chain import RAGChainService

# 创建 FastAPI 应用
app = FastAPI(
    title="医院 RAG 知识库 API",
    version="1.0.0",
    description="基于 LangChain + LangServe 的 RAG 系统，自动追踪文档来源",
    docs_url="/api/docs",
    redoc_url="/api/redoc"
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化服务
vector_store_service = VectorStoreService()
rag_service: Optional[RAGChainService] = None


def _build_chunking_llm() -> Optional[object]:
    if not settings.dashscope_api_key:
        return None
    try:
        from langchain_community.chat_models import ChatTongyi
    except Exception:
        return None

    return ChatTongyi(
        model_name="qwen-plus",
        temperature=0,
        dashscope_api_key=settings.dashscope_api_key,
    )


document_processor = DocumentProcessor(llm=_build_chunking_llm())


# API Key 认证
async def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key


# 请求/响应模型
class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = None
    mode: Optional[str] = "auto"  # auto | general_qa | medical_recommendation | disease_query | treatment_query


class QueryResponse(BaseModel):
    answer: str
    source_documents: List[dict]
    query_info: Optional[dict] = None


class InitializeRequest(BaseModel):
    documents_path: Optional[str] = None


@app.on_event("startup")
async def startup_event():
    """应用启动时的初始化"""
    print("=" * 60)
    print("医院 RAG 知识库系统启动中...")
    print("=" * 60)
    
    # 检查是否已有向量数据库
    if os.path.exists(settings.vector_db_path):
        print("\n检测到已存在的向量数据库，正在加载...")
        try:
            vector_store_service.load_vectorstore()
            global rag_service
            rag_service = RAGChainService(vector_store_service)
            rag_service.create_qa_chain()
            print("[OK] RAG 系统初始化完成")
        except Exception as e:
            print(f"[WARN] 加载向量数据库失败: {e}")
            print("请使用 POST /api/initialize 初始化系统")
    else:
        print("\n⚠ 未检测到向量数据库")
        print("请使用 POST /api/initialize 初始化系统")
    
    print("\n" + "=" * 60)
    print(f"API 文档: http://{settings.api_host}:{settings.api_port}/api/docs")
    print(f"LangServe Playground: http://{settings.api_host}:{settings.api_port}/rag/playground")
    print("=" * 60 + "\n")


@app.get("/")
async def root():
    """根路径"""
    return {
        "message": "医院 RAG 知识库 API",
        "version": "1.0.0",
        "docs": "/api/docs",
        "playground": "/rag/playground"
    }


@app.get("/api/health")
async def health_check():
    """健康检查（无需认证）"""
    return {
        "status": "healthy",
        "vector_db_initialized": rag_service is not None
    }


@app.post("/api/initialize")
async def initialize_system(
    request: InitializeRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    初始化 RAG 系统：加载文档、向量化、创建索引
    """
    try:
        documents_path = request.documents_path or settings.documents_path
        
        print(f"\n开始初始化 RAG 系统...")
        print(f"文档目录: {documents_path}")
        
        # 1. 加载和处理文档
        print("\n[1/3] 加载和切分文档...")
        chunks = document_processor.process_documents(documents_path)
        
        if len(chunks) == 0:
            raise HTTPException(
                status_code=400,
                detail=f"未在 {documents_path} 中找到任何文档"
            )
        
        # 2. 创建向量数据库
        print("\n[2/3] 创建向量数据库...")
        vector_store_service.create_vectorstore(chunks)
        
        # 3. 初始化 RAG 链
        print("\n[3/3] 初始化 RAG 链...")
        global rag_service
        rag_service = RAGChainService(vector_store_service)
        rag_service.create_qa_chain()
        
        print("\n[OK] RAG 系统初始化完成！")
        
        return {
            "status": "success",
            "message": "RAG 系统初始化完成",
            "documents_processed": len(chunks),
            "vector_db_path": settings.vector_db_path
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query", response_model=QueryResponse)
async def query_knowledge_base(
    request: QueryRequest,
    api_key: str = Depends(verify_api_key)
):
    """
    查询知识库（标准 API）
    
    返回格式包含：
    - answer: 生成的回答
    - source_documents: 来源文档列表（自动追踪）
    """
    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 系统未初始化，请先调用 POST /api/initialize"
        )
    
    try:
        # 使用带相似度分数的查询（优先使用前端传入的 top_k 和 mode）
        result = rag_service.query_with_scores(
            request.question, 
            top_k=request.top_k,
            mode=request.mode
        )
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    """
    上传单个文档到知识库
    """
    if rag_service is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 系统未初始化，请先调用 POST /api/initialize"
        )
    
    try:
        # 保存文件
        file_path = os.path.join(settings.documents_path, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 处理文档
        documents = document_processor.load_single_file(file_path)
        chunks = document_processor.split_documents(documents)
        
        # 添加到向量数据库
        vector_store_service.add_documents(chunks)
        
        return {
            "status": "success",
            "file_name": file.filename,
            "chunks_created": len(chunks)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents/list")
async def list_documents(api_key: str = Depends(verify_api_key)):
    """
    列出所有已上传的文档
    """
    try:
        documents_path = settings.documents_path
        files = []
        
        for root, dirs, filenames in os.walk(documents_path):
            for filename in filenames:
                if filename.endswith(('.pdf', '.docx', '.txt')):
                    file_path = os.path.join(root, filename)
                    files.append({
                        "file_name": filename,
                        "file_path": file_path,
                        "size": os.path.getsize(file_path)
                    })
        
        return {
            "documents": files,
            "total": len(files)
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# LangServe 集成：自动暴露 RAG 链为 API（带 Playground）
# ============================================================

@app.on_event("startup")
async def setup_langserve():
    """
    使用 LangServe 暴露 RAG 链
    这会自动创建：
    - POST /rag/invoke - 调用 RAG 链
    - POST /rag/batch - 批量调用
    - POST /rag/stream - 流式调用
    - GET /rag/playground - 交互式测试界面
    """
    if rag_service and rag_service.qa_chain:
        add_routes(
            app,
            rag_service.qa_chain,
            path="/rag",
            enabled_endpoints=["invoke", "batch", "stream", "stream_log", "playground"],
        )
        print("[OK] LangServe 路由已添加: /rag/*")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )
