"""检查项目库中是否有胸部X线相关项目"""
import json

json_path = r"c:\Users\26433\Desktop\work project\医院RAG\医院项目库\medical_items_database.json"

with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"项目库总数: {data['total_items']}\n")

# 搜索包含"X线"和"胸"的项目
xray_items = [item for item in data['items'] if 'X线' in item['name'] and '胸' in item['name']]

print(f"找到 {len(xray_items)} 个包含'X线'和'胸'的项目:\n")

for i, item in enumerate(xray_items[:20], 1):
    print(f"{i}. {item['name']}")
    print(f"   价格: {item['price']}元")
    print(f"   分类: {item['category']}")
    print()

# 搜索包含"胸部"和"X"的项目
print("\n" + "="*60)
chest_items = [item for item in data['items'] if '胸部' in item['name'] and 'X' in item['name']]
print(f"找到 {len(chest_items)} 个包含'胸部'和'X'的项目:\n")

for i, item in enumerate(chest_items[:10], 1):
    print(f"{i}. {item['name']} - {item['price']}元")

# 搜索所有包含"胸"的影像检查项目
print("\n" + "="*60)
chest_imaging = [item for item in data['items'] if '胸' in item['name'] and item['category'] == '影像检查']
print(f"找到 {len(chest_imaging)} 个包含'胸'的影像检查项目:\n")

for i, item in enumerate(chest_imaging[:15], 1):
    print(f"{i}. {item['name']} - {item['price']}元")

print("\n" + "="*60)
print("结论:")
if len(xray_items) > 0:
    print(f"✓ 项目库中有 {len(xray_items)} 个胸部X线相关项目")
else:
    print("✗ 项目库中没有找到'胸部X线平片'这个项目")
    print("  可能的原因:")
    print("  1. 项目名称不是'胸部X线平片'，而是其他类似名称")
    print("  2. 该项目在提取时被拆分成了多个项目")
    print("  3. 该项目没有被正确提取到项目库中")
