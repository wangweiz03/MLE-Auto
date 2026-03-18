import os
import subprocess

base = "./retrieved/WORK"
b = "./mlebench"
tasks = sorted(os.listdir(base))
print(tasks)

task = tasks[18]
taskf = task.strip()
# content = open(f"{b}/cleaned_{taskf}.txt", "r").read()
prompt = open("pmt.txt", "r").read().replace("<TASK>", taskf)
# 为每个任务启动一个新的 Claude 进程，物理隔绝上下文
cmd = f"codex --full-auto '$skill-creator {prompt} {b}/cleaned_{taskf}.txt'"
subprocess.run(cmd, shell=True)
    