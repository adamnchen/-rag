"""检查项目库中X线相关项目"""
import json

json_path = r"c:\Users\26433\Desktop\work project\医院RAG\医院项目库\medical_items_database.json"

with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"项目库总数: {data['total_items']}")
print("\n搜索包含'X线'或'胸部'的项目:\n")

xray_items = []
for item in data['items']:
    name = item['name']
    if 'X线' in name or 'X光' in name or '胸片' in name or ('胸部' in name and ('CT' in name or 'MRI' in name or '超声' in name or '彩超' in name)):
        xray_items.append(item)

print(f"找到 {len(xray_items)} 个相关项目:\n")

for i, item in enumerate(xray_items[:20], 1):
    print(f"{i}. {item['name']}")
    print(f"   分类: {item['category']}")
    print(f"   价格: {item['price']}元")
    print(f"   来源: {item['sources'][0] if item['sources'] else '无'}")
    print()

print("\n搜索精确匹配'胸部X线平片'的项目:\n")
exact_match = [item for item in data['items'] if '胸部X线平片' in item['name'] or 'X线胸片' in item['name']]
if exact_match:
    for item in exact_match:
        print(f"找到: {item['name']} - {item['price']}元")
else:
    print("未找到精确匹配'胸部X线平片'的项目")
    print("\n可能的原因:")
    print("1. 项目库中该项目的名称不是'胸部X线平片'")
    print("2. 该项目在临床路径文档中提到，但未被提取到项目库")
