"""将医院项目库录入向量数据库，用于智能推荐检查项目"""
import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain.schema import Document
from app.services.vector_store import VectorStoreService


def load_medical_items_from_json(json_path: str):
    """从JSON文件加载医学项目"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    docs = []
    for item in data['items']:
        name = item['name']
        category = item['category']
        price = item['price']
        sources = item.get('sources', [])
        
        content = f"""【医学检查项目】
项目名称：{name}
项目分类：{category}
项目价格：{price}元
适用场景：{category}相关疾病的诊断和检查
来源文档：{', '.join(sources[:3]) if sources else '临床路径标准'}

该项目常用于以下情况的诊断和检查：
- {category}相关症状的辅助诊断
- 疾病筛查和确诊
- 治疗前后的评估和监测
"""
        
        docs.append(Document(
            page_content=content,
            metadata={
                "doc_type": "medical_item",
                "item_name": name,
                "category": category,
                "price": price,
                "source": "medical_items_database",
                "file_name": f"项目库-{category}",
            }
        ))
    
    return docs


def main():
    json_path = r"c:\Users\26433\Desktop\work project\医院RAG\医院项目库\medical_items_database.json"
    
    if not os.path.exists(json_path):
        print(f"[ERROR] 项目库文件不存在: {json_path}")
        return
    
    print("正在加载医学项目库...")
    docs = load_medical_items_from_json(json_path)
    print(f"加载了 {len(docs)} 个医学检查项目")
    
    print("\n正在加载向量数据库...")
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    print("\n正在将项目库录入向量数据库...")
    vector_store.add_documents(docs)
    
    print(f"\n[OK] 成功将 {len(docs)} 个医学检查项目录入向量数据库")
    print("现在系统可以根据病历症状智能推荐检查项目了！")


if __name__ == "__main__":
    main()
