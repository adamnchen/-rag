"""
API 调用示例
"""
import requests
import json

# API 配置
BASE_URL = "http://localhost:8000"
API_KEY = "sk_hospital_rag_dev_123456"

headers = {
    "Content-Type": "application/json",
    "X-API-Key": API_KEY
}


def test_health():
    """测试健康检查"""
    print("=" * 60)
    print("测试健康检查")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/api/health")
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()


def test_query(question: str):
    """测试查询接口"""
    print("=" * 60)
    print(f"查询问题: {question}")
    print("=" * 60)
    
    payload = {
        "question": question,
        "top_k": 5
    }
    
    response = requests.post(
        f"{BASE_URL}/api/query",
        headers=headers,
        json=payload
    )
    
    print(f"状态码: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        
        print(f"\n【回答】")
        print(result["answer"])
        
        print(f"\n【参考文档】({len(result['source_documents'])} 个)")
        for doc in result["source_documents"]:
            print(f"\n  [{doc['rank']}] {doc['file_name']}")
            print(f"      相似度: {doc['similarity_score']:.4f}")
            if doc.get('page'):
                print(f"      页码: {doc['page']}")
            print(f"      内容预览: {doc['content_preview']}")
    else:
        print(f"错误: {response.text}")
    
    print()


def test_list_documents():
    """测试文档列表接口"""
    print("=" * 60)
    print("获取文档列表")
    print("=" * 60)
    
    response = requests.get(
        f"{BASE_URL}/api/documents/list",
        headers=headers
    )
    
    print(f"状态码: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        print(f"\n共 {result['total']} 个文档:")
        for doc in result["documents"]:
            print(f"  • {doc['file_name']} ({doc['size']} bytes)")
    else:
        print(f"错误: {response.text}")
    
    print()


def test_upload_document(file_path: str):
    """测试文档上传接口"""
    print("=" * 60)
    print(f"上传文档: {file_path}")
    print("=" * 60)
    
    with open(file_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(
            f"{BASE_URL}/api/documents/upload",
            headers={"X-API-Key": API_KEY},
            files=files
        )
    
    print(f"状态码: {response.status_code}")
    print(f"响应: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")
    print()


if __name__ == "__main__":
    # 1. 健康检查
    test_health()
    
    # 2. 查询文档列表
    test_list_documents()
    
    # 3. 测试查询
    test_questions = [
        "医院的探视时间是什么？",
        "住院需要准备什么材料？",
        "如何办理出院手续？"
    ]
    
    for question in test_questions:
        test_query(question)
    
    # 4. 上传新文档（可选）
    # test_upload_document("path/to/your/document.pdf")
