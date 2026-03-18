# import os
# from pathlib import Path

# def extract_code_blocks(md_content):
#     """
#     提取 Markdown 中的所有 python 代码块，不进行合并。
#     返回一个包含完整代码块文本（带标签）的列表。
#     """
#     blocks = []
#     lines = md_content.split('\n')
#     in_block = False
#     current_block = []

#     for line in lines:
#         if line.strip().startswith('```python'):
#             in_block = True
#             current_block.append(line)
#         elif in_block:
#             current_block.append(line)
#             if line.strip() == '```':
#                 blocks.append('\n'.join(current_block))
#                 current_block = []
#                 in_block = False
    
#     return blocks

# def process_raw_directory(root_path):
#     root = Path(root_path)
    
#     # 递归遍历所有文件夹
#     for md_file in root.rglob("*.md"):
#         # 排除逻辑：文件名包含 __compressed 或 __codeblock (避免循环处理)
#         if "__compressed" in md_file.name or "__codeblock" in md_file.name:
#             continue
        
#         print(f"Processing: {md_file}")
        
#         try:
#             with open(md_file, "r", encoding="utf-8") as f:
#                 content = f.read()
            
#             # 提取代码块
#             code_blocks = extract_code_blocks(content)
            
#             if not code_blocks:
#                 continue

#             # 构造新文件名：在原文件名后（扩展名前）加入 __codeblock
#             new_filename = f"{md_file.stem}__codeblock{md_file.suffix}"
#             output_path = md_file.parent / new_filename
            
#             # 将代码块写入新文件，块之间保留空行
#             with open(output_path, "w", encoding="utf-8") as f:
#                 f.write("\n\n".join(code_blocks))
                
#             print(f"Saved to: {new_filename}")
            
#         except Exception as e:
#             print(f"Error processing {md_file}: {e}")

# if __name__ == "__main__":
#     # 假设脚本在 raw 目录的同级运行，或者指定 raw 的绝对路径
#     RAW_PATH = "./raw" 
#     process_raw_directory(RAW_PATH)

from pathlib import Path
import shutil

# compressed 文件夹输入
org_list = [d for d in Path("./compressed").iterdir() if d.is_dir()]

for com in org_list:
    # 2. 找到所有 .md 文件
    mds = [m for m in com.iterdir() if m.name.endswith(".md")]
    
    # 3. 准备目标根目录
    target_dir = Path("./raw") / com.name
    target_dir.mkdir(parents=True, exist_ok=True) # 自动创建不存在的目录

    for md in mds:
        # 4. 修正变量名，从 m 改为 md
        new_name = md.name.replace(".compressed.md", "__compressed.md")
        dest_path = target_dir / new_name
        
        print(f"正在拷贝: {md.name} -> {dest_path}")
        shutil.copy(md, dest_path)

print("任务完成！")