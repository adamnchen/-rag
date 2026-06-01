"""
将 .doc 文件批量转换为 .docx 格式的脚本
"""
import os
import sys
from pathlib import Path

def convert_doc_to_docx_batch(directory):
    """批量转换 .doc 文件为 .docx"""
    try:
        import win32com.client
    except ImportError:
        print("错误：需要安装 pywin32")
        print("运行: pip install pywin32")
        return
    
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    
    doc_files = list(Path(directory).rglob("*.doc"))
    # 排除已经是 .docx 的文件
    doc_files = [f for f in doc_files if f.suffix == '.doc']
    
    print(f"找到 {len(doc_files)} 个 .doc 文件需要转换")
    
    converted = 0
    failed = 0
    
    for doc_file in doc_files:
        try:
            docx_file = doc_file.with_suffix('.docx')
            
            # 如果 .docx 已存在，跳过
            if docx_file.exists():
                print(f"跳过（已存在）: {doc_file.name}")
                continue
            
            print(f"转换中: {doc_file.name}")
            
            # 打开 .doc 文件
            doc = word.Documents.Open(str(doc_file.absolute()))
            
            # 另存为 .docx (格式代码 16 = docx)
            doc.SaveAs2(str(docx_file.absolute()), FileFormat=16)
            doc.Close()
            
            converted += 1
            print(f"  [OK] 成功转换为: {docx_file.name}")
            
        except Exception as e:
            failed += 1
            print(f"  [ERROR] 转换失败: {e}")
    
    word.Quit()
    
    print(f"\n转换完成:")
    print(f"  成功: {converted} 个文件")
    print(f"  失败: {failed} 个文件")
    print(f"  跳过: {len(doc_files) - converted - failed} 个文件")

if __name__ == "__main__":
    documents_dir = "data/documents"
    
    if not os.path.exists(documents_dir):
        print(f"错误：目录不存在: {documents_dir}")
        sys.exit(1)
    
    print("=" * 60)
    print("批量转换 .doc 文件为 .docx 格式")
    print("=" * 60)
    print(f"目标目录: {documents_dir}\n")
    
    convert_doc_to_docx_batch(documents_dir)
    
    print("\n转换完成后，请重新运行 init_rag.py 初始化向量数据库")
