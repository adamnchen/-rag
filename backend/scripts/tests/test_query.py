"""
测试查询脚本：测试 RAG 系统
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.services.vector_store import VectorStoreService
from app.services.rag_chain import RAGChainService
from app.core.config import settings


def main():
    print("=" * 60)
    print("RAG 系统测试查询")
    print("=" * 60)
    
    # 检查向量数据库是否存在
    if not os.path.exists(settings.vector_db_path):
        print("\n⚠ 向量数据库不存在，请先运行初始化:")
        print("  python init_rag.py")
        return
    
    try:
        # 加载向量数据库
        print("\n正在加载向量数据库...")
        vector_store_service = VectorStoreService()
        vector_store_service.load_vectorstore()
        
        # 初始化 RAG 链
        print("正在初始化 RAG 链...")
        rag_service = RAGChainService(vector_store_service)
        rag_service.create_qa_chain()
        
        print("\n[OK] 系统加载完成！\n")
        
        # 测试查询
        test_questions = [
            "医院的探视时间是什么？",
            "住院需要准备什么材料？",
            "如何办理出院手续？"
        ]
        
        print("=" * 60)
        print("测试查询")
        print("=" * 60)
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n【问题 {i}】{question}")
            print("-" * 60)
            
            result = rag_service.query_with_scores(question)
            
            print(f"\n【回答】\n{result['answer']}")
            
            print(f"\n【参考文档】({len(result['source_documents'])} 个)")
            for doc in result['source_documents']:
                print(f"\n  [{doc['rank']}] {doc['file_name']}")
                print(f"      相似度: {doc['similarity_score']:.4f}")
                print(f"      内容预览: {doc['content_preview']}")
            
            print("\n" + "=" * 60)
        
        # 交互式查询
        print("\n进入交互式查询模式（输入 'quit' 退出）\n")
        
        while True:
            question = input("请输入问题: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("再见！")
                break
            
            if not question:
                continue
            
            print("\n正在查询...")
            result = rag_service.query_with_scores(question)
            
            print(f"\n【回答】\n{result['answer']}")
            
            print(f"\n【参考文档】")
            for doc in result['source_documents']:
                print(f"  • {doc['file_name']} (相似度: {doc['similarity_score']:.4f})")
            
            print()
    
    except Exception as e:
        print(f"\n[ERROR] 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
