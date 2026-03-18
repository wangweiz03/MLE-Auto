import os
import subprocess
from pathlib import Path
import shutil
from tqdm import tqdm

def convert_ipynb_to_md():
    # 获取当前工作目录
    current_dir = Path(".")
    
    # 查找所有 .ipynb 文件（包括子目录）
    # 如果只想搜索当前一层，可以将 rglob 改为 glob
    notebooks = list(current_dir.rglob("*.ipynb"))
    
    if not notebooks:
        print("未找到任何 .ipynb 文件。")
        return

    print(f"找到 {len(notebooks)} 个文件，准备开始转换...")

    for nb_path in notebooks:
        # 跳过 Jupyter 自动生成的检查点文件
        if ".ipynb_checkpoints" in str(nb_path):
            continue
            
        print(f"正在转换: {nb_path}")
        
        try:
            # 使用 nbconvert 命令行工具进行转换
            # --to markdown 指定目标格式
            # nb_path 是文件路径
            subprocess.run([
                "jupyter", "nbconvert", 
                "--to", "markdown", 
                str(nb_path)
            ], check=True)
            
        except subprocess.CalledProcessError as e:
            print(f"转换失败 {nb_path}: {e}")
        except FileNotFoundError:
            print("错误：未找到 'jupyter' 命令。请确保已安装 nbconvert (pip install nbconvert)")
            return

    print("\n所有转换任务已完成！")

def clean_image():
    root = Path("./raw")
    # 建议先转成 list，避免在遍历时改变目录结构导致迭代器异常
    vote_dirs = list(root.rglob("vote:*"))

    for d in tqdm(vote_dirs):
        if d.is_dir():
            print(f"正在删除文件夹: {d}")
            # rmtree 可以删除非空文件夹
            shutil.rmtree(d) 
    
    
if __name__ == "__main__":
    # convert_ipynb_to_md()
    clean_image()