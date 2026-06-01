"""
从224个临床路径文档中提取检验检查项目，生成项目库
"""
import os
import re
import json
from pathlib import Path
from typing import List, Dict, Set
from collections import defaultdict
import random

try:
    from docx import Document as DocxDocument
except ImportError:
    print("请先安装 python-docx: pip install python-docx")
    exit(1)


class MedicalItemExtractor:
    """医学项目提取器"""
    
    def __init__(self, docs_dir: str):
        self.docs_dir = Path(docs_dir)
        self.items: Dict[str, Dict] = {}
        self.item_categories = defaultdict(set)
        
        self.keywords = [
            "检查", "检验", "化验", "影像", "超声", "CT", "MRI", "X线", "X光",
            "心电图", "脑电图", "B超", "彩超", "内镜", "胃镜", "肠镜",
            "血常规", "尿常规", "便常规", "生化", "肝功能", "肾功能",
            "凝血", "血型", "抗体", "病理", "活检", "穿刺"
        ]
        
        self.price_ranges = {
            "血常规": (20, 50),
            "尿常规": (10, 30),
            "便常规": (10, 25),
            "生化": (80, 200),
            "肝功能": (40, 100),
            "肾功能": (40, 100),
            "凝血": (50, 120),
            "血型": (20, 40),
            "心电图": (25, 60),
            "X线": (50, 150),
            "CT": (200, 800),
            "MRI": (400, 1500),
            "超声": (80, 300),
            "彩超": (100, 400),
            "内镜": (200, 600),
            "病理": (150, 500),
            "穿刺": (200, 800),
            "其他": (30, 200)
        }
    
    def extract_from_docx(self, file_path: Path) -> List[str]:
        """从 docx 文件中提取项目"""
        try:
            doc = DocxDocument(str(file_path))
            text = "\n".join([para.text for para in doc.paragraphs])
            return self._extract_items_from_text(text, file_path.name)
        except Exception as e:
            print(f"[WARN] 读取 {file_path.name} 失败: {e}")
            return []
    
    def extract_from_doc(self, file_path: Path) -> List[str]:
        """从 doc 文件中提取项目（需要先转换为 docx）"""
        docx_path = file_path.with_suffix('.docx')
        if docx_path.exists():
            return self.extract_from_docx(docx_path)
        
        try:
            import win32com.client
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            doc = word.Documents.Open(str(file_path.absolute()))
            doc.SaveAs2(str(docx_path.absolute()), FileFormat=16)
            doc.Close()
            word.Quit()
            
            return self.extract_from_docx(docx_path)
        except Exception as e:
            print(f"[WARN] 转换 {file_path.name} 失败: {e}")
            return []
    
    def _extract_items_from_text(self, text: str, source_file: str) -> List[str]:
        """从文本中提取检验检查项目"""
        items = []
        
        patterns = [
            r'[（(]?必需[）)]?[:：]?\s*([^。\n]+)',
            r'[（(]?必查[）)]?[:：]?\s*([^。\n]+)',
            r'检查[:：]\s*([^。\n]+)',
            r'检验[:：]\s*([^。\n]+)',
            r'化验[:：]\s*([^。\n]+)',
            r'辅助检查[:：]\s*([^。\n]+)',
            r'实验室检查[:：]\s*([^。\n]+)',
            r'影像学检查[:：]\s*([^。\n]+)',
            r'(\d+[、.])\s*([^。\n]+(?:检查|检验|化验|超声|CT|MRI|X线)[^。\n]*)',
        ]
        
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                item_text = match.group(1) if len(match.groups()) == 1 else match.group(2)
                items.extend(self._parse_item_list(item_text))
        
        for keyword in self.keywords:
            pattern = rf'([^，。；\n]*{keyword}[^，。；\n]*)'
            matches = re.finditer(pattern, text)
            for match in matches:
                item = match.group(1).strip()
                if self._is_valid_item(item):
                    items.append(item)
        
        return list(set(items))
    
    def _parse_item_list(self, text: str) -> List[str]:
        """解析项目列表（可能用逗号、顿号、分号分隔）"""
        items = []
        separators = r'[，、；,;]'
        parts = re.split(separators, text)
        
        for part in parts:
            part = part.strip()
            part = re.sub(r'^\d+[、.]', '', part)
            part = re.sub(r'^[（(]?\d+[）)]', '', part)
            
            if self._is_valid_item(part):
                items.append(part)
        
        return items
    
    def _is_valid_item(self, item: str) -> bool:
        """判断是否是有效的检验检查项目"""
        if len(item) < 3 or len(item) > 50:
            return False
        
        if any(kw in item for kw in ["临床路径", "标准住院", "出院", "入院", "手术", "治疗方案"]):
            return False
        
        if any(kw in item for kw in self.keywords):
            return True
        
        medical_terms = ["常规", "功能", "抗原", "抗体", "标志物", "因子", "酶", "电解质"]
        if any(term in item for term in medical_terms):
            return True
        
        return False
    
    def _categorize_item(self, item: str) -> str:
        """对项目进行分类"""
        categories = {
            "血液检验": ["血常规", "血型", "血清", "血浆", "凝血", "血沉"],
            "生化检验": ["生化", "肝功能", "肾功能", "电解质", "血糖", "血脂", "酶"],
            "尿液检验": ["尿常规", "尿液", "尿培养"],
            "粪便检验": ["便常规", "粪便", "大便"],
            "影像检查": ["CT", "MRI", "X线", "X光", "造影"],
            "超声检查": ["超声", "彩超", "B超", "多普勒"],
            "心电检查": ["心电图", "ECG", "动态心电"],
            "内镜检查": ["内镜", "胃镜", "肠镜", "支气管镜", "膀胱镜"],
            "病理检查": ["病理", "活检", "穿刺", "细胞学"],
            "免疫检验": ["抗体", "抗原", "免疫", "标志物"],
        }
        
        for category, keywords in categories.items():
            if any(kw in item for kw in keywords):
                return category
        
        return "其他检查"
    
    def _estimate_price(self, item: str, category: str) -> int:
        """估算项目价格"""
        for key, (min_price, max_price) in self.price_ranges.items():
            if key in item:
                return random.randint(min_price, max_price)
        
        category_prices = {
            "血液检验": (20, 100),
            "生化检验": (50, 200),
            "尿液检验": (10, 40),
            "粪便检验": (10, 30),
            "影像检查": (100, 800),
            "超声检查": (80, 400),
            "心电检查": (25, 100),
            "内镜检查": (200, 600),
            "病理检查": (150, 500),
            "免疫检验": (80, 300),
            "其他检查": (30, 200)
        }
        
        min_price, max_price = category_prices.get(category, (30, 200))
        return random.randint(min_price, max_price)
    
    def process_all_documents(self):
        """处理所有文档"""
        print(f"开始扫描目录: {self.docs_dir}")
        
        doc_files = list(self.docs_dir.rglob("*.doc")) + list(self.docs_dir.rglob("*.docx"))
        doc_files = [f for f in doc_files if not f.name.startswith("~$")]
        
        print(f"找到 {len(doc_files)} 个文档文件")
        
        for idx, file_path in enumerate(doc_files, 1):
            print(f"[{idx}/{len(doc_files)}] 处理: {file_path.name}")
            
            if file_path.suffix.lower() == '.docx':
                items = self.extract_from_docx(file_path)
            else:
                items = self.extract_from_doc(file_path)
            
            for item in items:
                item_clean = self._clean_item_name(item)
                if item_clean not in self.items:
                    category = self._categorize_item(item_clean)
                    price = self._estimate_price(item_clean, category)
                    
                    self.items[item_clean] = {
                        "name": item_clean,
                        "category": category,
                        "price": price,
                        "sources": [file_path.name]
                    }
                    self.item_categories[category].add(item_clean)
                else:
                    if file_path.name not in self.items[item_clean]["sources"]:
                        self.items[item_clean]["sources"].append(file_path.name)
        
        print(f"\n[OK] 提取完成，共找到 {len(self.items)} 个不同的检验检查项目")
    
    def _clean_item_name(self, item: str) -> str:
        """清理项目名称"""
        item = re.sub(r'[（(].*?[）)]', '', item)
        item = re.sub(r'\s+', '', item)
        item = item.strip('：:，,。；;')
        return item
    
    def save_to_json(self, output_path: str):
        """保存为 JSON 格式"""
        output = {
            "total_items": len(self.items),
            "categories": {cat: len(items) for cat, items in self.item_categories.items()},
            "items": list(self.items.values())
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        
        print(f"[OK] 项目库已保存到: {output_path}")
    
    def save_to_csv(self, output_path: str):
        """保存为 CSV 格式"""
        import csv
        
        with open(output_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['项目名称', '分类', '价格(元)', '来源文档数', '来源文档示例'])
            
            for item in sorted(self.items.values(), key=lambda x: x['category']):
                writer.writerow([
                    item['name'],
                    item['category'],
                    item['price'],
                    len(item['sources']),
                    item['sources'][0] if item['sources'] else ''
                ])
        
        print(f"[OK] 项目库已保存到: {output_path}")
    
    def print_summary(self):
        """打印统计摘要"""
        print("\n" + "="*60)
        print("项目提取统计")
        print("="*60)
        print(f"总项目数: {len(self.items)}")
        print(f"\n按分类统计:")
        for category in sorted(self.item_categories.keys()):
            print(f"  {category}: {len(self.item_categories[category])} 项")
        
        print(f"\n价格统计:")
        prices = [item['price'] for item in self.items.values()]
        print(f"  最低价格: {min(prices)} 元")
        print(f"  最高价格: {max(prices)} 元")
        print(f"  平均价格: {sum(prices) // len(prices)} 元")
        
        print(f"\n高频项目 TOP 10:")
        sorted_items = sorted(self.items.values(), key=lambda x: len(x['sources']), reverse=True)
        for idx, item in enumerate(sorted_items[:10], 1):
            print(f"  {idx}. {item['name']} - 出现在 {len(item['sources'])} 个文档中")
        print("="*60)


def main():
    docs_dir = r"c:\Users\26433\Desktop\work project\医院RAG\224个病种临床路径（2019年版）"
    output_dir = r"c:\Users\26433\Desktop\work project\医院RAG\backend"
    
    if not os.path.exists(docs_dir):
        print(f"[ERROR] 文档目录不存在: {docs_dir}")
        return
    
    extractor = MedicalItemExtractor(docs_dir)
    
    extractor.process_all_documents()
    
    extractor.print_summary()
    
    json_path = os.path.join(output_dir, "medical_items_database.json")
    extractor.save_to_json(json_path)
    
    csv_path = os.path.join(output_dir, "medical_items_database.csv")
    extractor.save_to_csv(csv_path)
    
    print(f"\n[OK] 项目库生成完成！")
    print(f"  - JSON 格式: {json_path}")
    print(f"  - CSV 格式: {csv_path}")


if __name__ == "__main__":
    main()
