from tools.summary.tree_standardizer import stdz
from tools.summary.dir_size_measurer import szmeas
from tools.summary.category import catg
from tools.summary.if_gpu import cgpu
from tools.summary.metric_validation import meva
from tools.summary.agg_trajectories import aggt
import os
from pathlib import Path

def summary(comps_dir_1, comps_dir_2, csv_name, json_name_1, json_name_2, TIMEOUT=15):
    all_subdirs_1 = sorted([comps_dir_1 / di for di in os.listdir(comps_dir_1)])
    # 如果没有找到任何符合条件的子文件夹，退出
    if all_subdirs_1:
        print("=========================【标准化文件树信息】=========================")
        stdz(all_subdirs_1, csv_name)
        print("=========================【统计文件夹大小】=========================")
        szmeas(all_subdirs_1, csv_name, TIMEOUT)
        print("=========================【分类模态和任务类型】=========================")
        catg(all_subdirs_1, csv_name)
        print("=========================【判断CPU/GPU适用性】=========================")
        cgpu(all_subdirs_1, csv_name)
        print("=========================【metric模拟测试】=========================")
        meva(all_subdirs_1, csv_name)
    
    all_subdirs_2 = sorted([comps_dir_2 / di for di in os.listdir(comps_dir_2)])
    if all_subdirs_2:
        print("=========================【聚合prepare轨迹】=========================")
        aggt(all_subdirs_2, "prepares.json", json_name_1)
    