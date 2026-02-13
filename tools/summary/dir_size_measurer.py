import os
import sys
from pathlib import Path
import pandas as pd

import signal
from functools import wraps
from tqdm import tqdm

def timeout(seconds, default_return=None):
    """超时装饰器，超时后返回默认值"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 保存原来的信号处理器
            original_handler = signal.getsignal(signal.SIGALRM)
            
            def timeout_handler(signum, frame):
                # 超时处理器会抛出异常
                raise Exception(f"函数执行超时（{seconds}秒）")
            
            # 设置信号处理器（仅适用于Unix/Linux）
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(seconds)
            
            try:
                result = func(*args, **kwargs)
                return result
            except Exception:
                # 超时发生时返回默认值
                print(f"\n警告: 文件夹统计超时 ({seconds}秒)，跳过此文件夹")
                return default_return
            except Exception as e:
                # 其他异常也返回默认值，不中断程序
                print(f"\n警告: 文件夹统计出错: {e}，跳过此文件夹")
                return default_return
            finally:
                # 恢复原来的信号处理器
                signal.alarm(0)
                signal.signal(signal.SIGALRM, original_handler)
        return wrapper
    return decorator

def format_size(size_bytes):
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"

def szmeas(all_subdirs: list = None, csv_name="overview.csv", TIMEOUT=5):
    @timeout(TIMEOUT, default_return=-1)  # 30秒超时，超时返回-1
    def get_folder_size_with_progress(folder_path, show_progress=True):
        """计算文件夹大小，显示进度"""
        
        # 首先检查文件夹是否存在
        if not os.path.exists(folder_path):
            print(f"\n警告: 文件夹不存在: {folder_path}")
            return -1, "Nonexistent Directory"
        
        total_size = 0
        file_count = 0
        
        # 先统计文件数量用于进度显示
        if show_progress:
            try:
                for root, dirs, files in os.walk(folder_path):
                    file_count += len(files)
            except Exception as e:
                print(f"\n警告: 遍历文件夹出错: {e}")
                return -1, f"File Counting Timed Out({TIMEOUT}s)"
        
        # 如果没有文件，直接返回0
        if file_count == 0:
            return 0, "No File"
        
        processed_files = 0
        try:
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    filepath = os.path.join(root, file)
                    try:
                        total_size += os.path.getsize(filepath)
                        processed_files += 1
                        
                        if show_progress:
                            progress = (processed_files / file_count) * 100
                            sys.stdout.write(f"\r[{folder_path}] 进度: {progress:.1f}% ({processed_files}/{file_count} 文件)")
                            sys.stdout.flush()
                            
                    except (OSError, PermissionError):
                        continue  # 跳过无法访问的文件
        except Exception as e:
            print(f"\n警告: 计算文件大小时出错: {e}")
            return -1, f"Size Measurement Timed Out({TIMEOUT}s), File Count: {file_count}"
        
        if show_progress:
            print()  # 换行
        
        return total_size, ""
    """主函数"""
    
    raws = []
    pubs = []
    for subdir in tqdm(all_subdirs):
        # 统计raw文件夹
        raw_path = f'{subdir}/raw'
        print(f"统计raw文件夹: {raw_path}")
        size_bytes, message = get_folder_size_with_progress(raw_path, show_progress=True)
        raw_size_str = format_size(size_bytes) if size_bytes >= 0 else message
        raws.append(raw_size_str)
        print(f"raw文件夹大小: {raw_size_str}")
        
        # 统计public文件夹
        publik_path = f'{subdir}/data/public'
        print(f"统计public文件夹: {publik_path}")
        size_bytes, message = get_folder_size_with_progress(publik_path, show_progress=True)
        pub_size_str = format_size(size_bytes) if size_bytes >= 0 else message
        pubs.append(pub_size_str)
        print(f"public文件夹大小: {pub_size_str}")
    
    print("所有目录统计完成！")
    
    # 更新CSV文件
    try:
        # 尝试读取现有的CSV文件
        if os.path.exists(csv_name):
            csv = pd.read_csv(csv_name)
            print(f"找到现有的 {csv_name} 文件，包含 {len(csv)} 行记录")
        else:
            # 如果文件不存在，创建一个新的DataFrame
            csv = pd.DataFrame({
                'Name': dirs,
                'Raw Size': [''] * len(dirs),
                'Final Size': [''] * len(dirs)
            })
            print(f"创建新的 {csv_name} 文件")
        
        # 更新大小信息
        csv['Raw Size'] = raws
        csv['Final Size'] = pubs
        
        # 保存到CSV
        csv.to_csv(csv_name, index=False)
        print(f"数据已保存到 {csv_name}")
            
    except Exception as e:
        print(f"保存CSV文件时出错: {e}")

if __name__ == "__main__":
    pass