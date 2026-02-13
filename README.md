# AutoTask-1.0

## 综述

针对 Kaggle Competition 标准化问题提供了一个完整、端到端的 Agentic Pipeline:
- 输入 Kaggle Competition 名称列表，即得
  - 自动初始化标准文件树
  - 自动下载数据并解压缩
  - 自动访问网页爬取信息
  - 调用工具提取文件信息
  - 整合信息输出描述文档
  - 可重试自动构建任务包
  - 自动构建结果评估程序
- 全盘整理任务属性、轨迹及验证
  - 任务包大小
  - 任务类型与模态
  - 任务 CPU/GPU 适用性
  - 运行验证评估程序可行性

试运行，Kimi-k2.5 模型驱动下任务试构建成功率 22/23；
该任务失败原因为包含敏感信息：

```
LLM API error: Input data may contain inappropriate content
```

## 优势

耗时：4 小时构建 23 个任务，约 10 分钟完成 1 个任务；
成本低廉。

## 使用

### Quick Start

```
uv sync
```
填充`.env`信息；
填充`source.txt`任务单；
```
uv run main.py
```

### 底层

`utils/chat.py`: 模型体；
`utils/nodes.py`: 核心流程；
`utils/prompts.py`: 提示词；
`design.py`: LangGraph 图结构设计；
`tools/tools.py`: 可调用工具；
`tools/summary`: 后处理例程。

## 展望

并发化；
目前实现了粗略的单任务内工作记忆，考虑加入跨任务高级记忆；
对任务轨迹的定义与存储随之应当完善；
在更复杂的原始任务上进行测试。
