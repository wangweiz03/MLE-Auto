# 基于 OpenEvolve 的机器学习任务自动化方案

## 日志

v1.0.1(2026/02/20):
- 新增支持**跨任务**并发
  - 在 `main.py` 入口处设置并发
  - 为每个任务的 `OpenEvolve` 类初始化独立的 `logger`，调整各模块 `logging` 逻辑，避免 `logging` 串扰，且保持 `logging` 详尽，方便后续开发
  - 在组件中，可以通过选择全局 `logger` (无输出)和 `self.logger` (输出)来决定输出 logging 的内容
- 优化评分逻辑，设置分数分段自适应归一化逻辑
- 入口简洁化，输入内容为
  - `package`: `competition/` 下的任务包（你需要把任务包放到该指定目录下）
  - `max_concurrent`: 最大**跨任务**并发数
   
v1.0.0(2026/02/20):
- 调整 `openevolve` 对接自动化机器学习任务构建

## Quick Start

从 AutoTask 中获取任务包，放入 `competition/xxx` 下

在 `main.py` 中指定名称 `TASK = "xxx"` 

运行 `main.py`
