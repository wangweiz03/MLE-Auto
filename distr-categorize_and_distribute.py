import os
from pathlib import Path
import shutil
import pandas as pd
from tqdm import tqdm

# 将 raw 的 cleaned.txt 分发到 category 和 modality 中；将 mlebench 的 description 做分类
# 可选择要分发的文件
def should_keep(path):
    name = path.name
    if name == "summed.txt":
        return True
    if name.endswith("__compressed.md"):
        return False
    if name.endswith("__codeblock.md"):
        return False
    if path.suffix in [".py", ".R"]:
        return True
    if name.endswith(".md"):
        return True
    return False

def process(src="mlebench", typ="modality"):
    orig = Path(f"/root/datasets2/SuperML-SKILLS/GoldBook/{src}").resolve()
    target = Path(f"/root/datasets2/SuperML-SKILLS/GoldBook/{src}-{typ}").resolve()

    # 1. 获取目录列表
    if src == "mlebench":
        ipynb_dirs = sorted([d for d in orig.iterdir() if str(d.name).startswith("summed_")])
    else:
        ipynb_dirs = sorted([d for d in orig.iterdir() if d.is_dir()])

    # 2. 读取分类表 category.csv (文件较大)
    df = pd.read_csv("/root/wzwang/wwz_tmp/LangGraph/scrape/category.csv")
    # descr = pd.read_csv("essence.csv")

    # 3. 遍历 notebook 目录
    for n_dir in tqdm(ipynb_dirs):
        if src == "mlebench":
            slug = n_dir.name.strip().split("_")[1].split(".")[0]
        else:
            slug = n_dir.name.strip()
        
        # 实时查找该 Slug 对应的行
        match_row = df[df['Slug'] == slug]
        
        if not match_row.empty:
            # 提取数据并转为字符串，处理潜在的 NaN
            raw_modalities = str(match_row['Modality'].values[0])
            task = str(match_row['Task'].values[0])
            
            # --- 核心改动：支持多种模态 ---
            # 假设格式是 "Text,Tabular" -> 分解为 ["Text", "Tabular"]
            modality_list = [m.strip() for m in raw_modalities.split(',')]
            
            if src == "mlebench":
                source_file = n_dir
            else:
                source_file = n_dir
                
            for mod in modality_list:
                if typ != "nodiv":
                    if typ == "category":
                        category_name = f"{mod}_{task}"
                    elif typ == "modality":
                        category_name = mod
                    
                    t = target / category_name
                    t.mkdir(parents=True, exist_ok=True)
                else:
                    t = target
                    t.mkdir(parents=True, exist_ok=True)
                
                if src == "mlebench":
                    dest_file = t / n_dir.name.strip()
                    shutil.copy(source_file, dest_file)
                else:
                    dest_file = t / n_dir.name.strip()
                    shutil.copytree(source_file, dest_file)
                    if (dest_file/"description.txt").exists():
                        os.remove(dest_file/"description.txt")
                    rmv = [d for d in dest_file.iterdir() if not should_keep(d)]
                    for r in rmv:
                        if r.is_dir():
                            shutil.rmtree(r)  # 递归删除文件夹
                        else:
                            r.unlink()        # 删除文件
                    remaining = [f.name for f in dest_file.iterdir()]
                    # 如果删除后文件夹只剩下 cleaned.txt，或者干脆空了，则删除整个文件夹
                    if remaining == ["cleaned.txt"] or not remaining:
                        print(f"文件夹 {dest_file.name} 只有 cleaned.txt 或为空，正在删除...")
                        shutil.rmtree(dest_file)
                    else:
                        print(f"文件夹 {dest_file.name} 已保留核心文件: {remaining}")
                
                # with open(dest_file/"description.txt", "w", encoding="utf-8") as file:
                #     row = descr[descr['Slug'] == slug]
                #     overview = str(row['Overview'].iloc[0])
                #     dataset_desc = str(row['DatasetDescription'].iloc[0])
                #     full_description = f"@ OVERVIEW\n{overview}\n\n@ DATASET DESCRIPTION\n{dataset_desc}"
                #     file.write(full_description)
                    
                print(f"✅ Copied {slug}")
                
                if typ == "nodiv":
                    break
        else:
            # print(f"Skip {slug}: No match in CSV")
            pass
        
process("raw", "nodiv")