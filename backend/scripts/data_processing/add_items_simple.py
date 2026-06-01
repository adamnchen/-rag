"""将医院项目库录入向量数据库（增强版，增加症状描述提高语义相似度）"""
import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.services.vector_store import VectorStoreService


def create_medical_item_documents():
    """创建医学项目文档（增加症状描述，提高与病历的语义相似度）"""
    json_path = r"c:\Users\26433\Desktop\work project\医院RAG\医院项目库\medical_items_database.json"
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 根据分类添加详细的症状和疾病描述
    symptom_mapping = {
        "血液检验": "适用于发热、感染、贫血、出血、炎症、白细胞异常、血小板异常等症状的诊断和评估。常用于急性感染、慢性炎症、血液系统疾病的辅助诊断",
        "生化检验": "适用于肝功能异常、肾功能异常、电解质紊乱、糖尿病、高血脂、黄疸、腹痛、乏力等症状的诊断。用于肝病、肾病、代谢性疾病的评估",
        "尿液检验": "适用于尿路感染、尿频、尿急、尿痛、血尿、蛋白尿、肾脏疾病、糖尿病、泌尿系统疾病的诊断",
        "粪便检验": "适用于腹泻、便血、腹痛、消化不良、消化道疾病、寄生虫感染、肠道炎症的诊断",
        "影像检查": "适用于骨折、外伤、肿瘤、炎症、器官病变、胸痛、腹痛、头痛、咳嗽、发热等症状的影像学诊断和评估。包括X线、CT、MRI等检查",
        "超声检查": "适用于腹痛、肝胆疾病、泌尿系统疾病、妇科疾病、心脏疾病、甲状腺疾病、血管疾病的超声诊断",
        "心电检查": "适用于胸痛、心悸、气短、心律失常、冠心病、心肌梗死、高血压等心脏疾病的诊断",
        "内镜检查": "适用于消化道出血、胃痛、腹痛、吞咽困难、反酸、呕吐、消化道肿瘤的内镜诊断",
        "病理检查": "适用于肿瘤诊断、组织活检、细胞学检查、疾病确诊、良恶性鉴别",
        "免疫检验": "适用于自身免疫性疾病、肿瘤标志物检测、感染性疾病、过敏性疾病的免疫学诊断",
        "其他检查": "适用于各类疾病的辅助诊断和评估"
    }
    
    docs = []
    
    for item in data['items']:
        name = item['name']
        category = item['category']
        price = item['price']
        
        symptom_desc = symptom_mapping.get(category, f"{category}相关疾病的诊断、筛查和监测")
        
        content = f"""【医学检查项目】{name}
项目分类：{category}
项目价格：{price}元
临床应用：{symptom_desc}
检查说明：{name}是{category}的常用检查项目，用于疾病的诊断、鉴别诊断和治疗效果监测
"""
        
        docs.append(Document(
            page_content=content,
            metadata={
                "doc_type": "medical_item",
                "item_name": name,
                "category": category,
                "price": price,
                "file_name": f"项目库-{category}",
                "source": "medical_items_database",
            }
        ))
    
    return docs


def main():
    print("正在加载医学项目库...")
    docs = create_medical_item_documents()
    print(f"加载了 {len(docs)} 个医学检查项目")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "；", ";", "，", ",", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = idx
        chunk.metadata["global_chunk_id"] = f"medical_item_{idx}"
    
    print(f"生成了 {len(chunks)} 个文档片段")
    
    print("\n正在加载向量数据库...")
    vector_store = VectorStoreService()
    vector_store.load_vectorstore()
    
    print("\n正在将项目库录入向量数据库...")
    vector_store.add_documents(chunks)
    
    print(f"\n[OK] 成功将医学项目库录入向量数据库")
    print("现在系统可以根据病历症状智能推荐检查项目了！")
    print("\n提示：项目库文档已增加症状描述，提高了与病历的语义相似度")


if __name__ == "__main__":
    main()
