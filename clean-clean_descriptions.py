import re
from pathlib import Path

t = "mlebench" # or raw
orig = Path(t).resolve()
ds = sorted([d for d in orig.iterdir()])

for d in ds:
    if "description" not in str(d.name):
        continue
    # 注意：这里应该是 d / "description.txt"，ds 是列表
    if t == "raw":
        file_path = d / "description.txt"
    else:
        file_path = d
    if not file_path.exists():
        continue
        
    raw_text = open(file_path, "r", encoding="utf-8").read()
    
    # 1. 去除 Dataset 信号
    txt_main = raw_text
    
    # 2. 按长横线切分
    sections = re.split(r'\n\s*-{5,}\s*\n', txt_main)
    cleaned = ""
    for s in sections:
        content = s.strip()
        if ("# Description" in content 
            or "# Evaluation" in content 
            or "# Context" in content
            or "# Overview" in content
            or "# Dataset Description" in content
        ):
            cleaned += content + "\n\n\n"

    # 3. 去除典型大块噪声
    noise = [
        r"Acknowledg", r"Timeline", r"Host", r"Leader", r"Regist", r"Question", r"Get",
        r"Organiz", r"Resource", r"Citation"
        ]
    for n in noise:
        pattern = rf'#+[^#\n]*{n}[^\n]*\n(?s:.*?)(?=\n#|$)'
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
    
    # 4. 去除细碎噪点
    cleaned = re.sub(r'!\[.*?\]\(.*?\)', '', cleaned)
    cleaned = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', cleaned)
    cleaned = re.sub(r'<[^>]+>', '', cleaned)
    cleaned = re.sub(r'https?://\S+', '', cleaned)
    cleaned = cleaned.replace("@ OVERVIEW", "")
    cleaned = cleaned.replace("@ DATASET DESCRIPTION", "")
    cleaned = re.sub(r'\n\s*\n', '\n\n', cleaned).strip()
    
    if cleaned == "":
        print(f"WARNING: {d} EMPTY")
    
    if t == "raw":
        open(d/"cleaned.txt", "w").write(cleaned)
    else:
        open(orig/f"cleaned_{d.name.split('_')[1]}", "w").write(cleaned)

    # 接下来你可以对 cleaned 进行保存或打印
    print(f"--- Processed {d.name} ---")
    
    
    # cleaned = re.sub(r'#+ Acknowledg.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+ Submission.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+.*Timeline.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+.*Host.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+ Leaderboard.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+ Regist.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+ Question.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    # cleaned = re.sub(r'#+ Getting.*?(?=\n#|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)