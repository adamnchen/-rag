"""完整测试脚本"""
import requests
import json

API_URL = "http://localhost:8000/api/query"
API_KEY = "sk_hospital_rag_dev_123456"

print("=" * 80)
print("完整流程测试")
print("=" * 80)

# 测试 1: 克罗恩病查询，top_k=10
print("\n[测试 1] 查询: 克罗恩病应该如何处置 (top_k=10)")
print("-" * 80)

try:
    response = requests.post(
        API_URL,
        headers={
            "Content-Type": "application/json",
            "X-API-Key": API_KEY
        },
        json={
            "question": "克罗恩病应该如何处置",
            "top_k": 10
        },
        timeout=60
    )
    
    if response.status_code == 200:
        result = response.json()
        
        print(f"\n✓ 请求成功 (状态码: {response.status_code})")
        print(f"\n返回文档数: {len(result['source_documents'])}")
        print(f"query_info.top_k: {result.get('query_info', {}).get('top_k', 'N/A')}")
        
        if len(result['source_documents']) == 10:
            print("✓ top_k=10 生效")
        else:
            print(f"✗ top_k 未生效，期望 10，实际 {len(result['source_documents'])}")
        
        print("\n第 1 条参考文档:")
        if result['source_documents']:
            doc1 = result['source_documents'][0]
            print(f"  文件名: {doc1['file_name']}")
            print(f"  相似度: {doc1.get('similarity_score', 'N/A')}")
            print(f"  内容前 300 字:")
            print(f"  {doc1['content'][:300]}")
            
            # 检查结构化标记
            has_doc_tag = "【文档】" in doc1['content']
            has_section_tag = "【章节】" in doc1['content']
            
            print(f"\n  包含【文档】标记: {'是' if has_doc_tag else '否'}")
            print(f"  包含【章节】标记: {'是' if has_section_tag else '否'}")
            
            if has_doc_tag or has_section_tag:
                print("\n✓ 结构化切分已生效")
            else:
                print("\n✗ 结构化切分未生效，向量库需要重建")
                print("  执行: Remove-Item -Recurse -Force .\\data\\vectordb")
                print("  执行: python init_rag.py")
        
        print("\n生成的回答:")
        print(result['answer'][:500])
        
    else:
        print(f"\n✗ 请求失败 (状态码: {response.status_code})")
        print(f"错误: {response.text}")
        
except requests.exceptions.ConnectionError:
    print("\n✗ 无法连接到后端服务")
    print("  请确认后端是否在运行: python main.py")
except Exception as e:
    print(f"\n✗ 测试失败: {e}")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)
