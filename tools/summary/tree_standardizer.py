import os
import shutil
from pathlib import Path
import pandas as pd

def stdz(all_subdirs: list = None, csv_name = "overview.csv"):
    # make stat csv
    csv = pd.DataFrame(columns=['Name', 'Modality',
                                'Task', 'Raw Size', 'Final Size',
                                'CPU/GPU', 'Source', 'Metric', 'NOTE',
                                'Server Location'
                                ])
    
    # 使用子文件夹的完整路径作为Name
    csv['Name'] = [str(subdir.name) for subdir in all_subdirs]
    csv['Source'] = 'AutoTask'
    csv['Server Location'] = [str(subdir) for subdir in all_subdirs]
    csv.to_csv(csv_name, index=False)
    
    print(f"处理完成！共处理了 {len(all_subdirs)} 个子文件夹")
    print(f"结果已保存到: {csv_name}")

if __name__ == "__main__":
    pass