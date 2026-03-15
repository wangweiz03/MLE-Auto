# AutoTask

## 日志

v1.2.0-async-v1.0.4(2026/03/15):
- 提供高速异步版本
- debug

v1.1.2(2026/03/02):
- 去除网页爬取，由 `info.csv` 快速获取
- debug

v1.1.1(2026/02/20):
- 实现与 OpenEvolve 系统的对接
  - 自动化构建 `init.py`
  - 自动化构建 `config.yaml`
  - 把 CSV 中的 metadata 补充到 `description.txt` 中
- 优化其他内容

v1.0.1(2026/02/13): 
- 基于 GLM-5 新测试 10+ 竞赛项目，成功率保持在高位，处理了所有 3 则失败情况
  - 识别并修复了 `uv` 环境中 `pillow` 包缺失问题
  - 识别 tool calling 死循环问题，引入单轮内 tool calling 上限 `self.max_tool_call` 修复
  - 识别代码段(`<code>...</code>`)提取错误情况，改进为更鲁棒的代码提取逻辑
- 优化了工具代码，信息获取更丰富

v1.0.0(2026/02/12):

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

信息收集全面可靠

框架具有一定鲁棒性，测试成功率高

4 小时构建 23 个任务，约 10 分钟完成 1 个任务，耗时短

成本低廉

## 使用

### Quick Start

装载环境:
```
uv sync
```
填充`.env`信息:
```
OPENAI_API_KEY="sk-..."
OPENAI_API_BASE=".../v1"
MODEL="glm-5"
KAGGLE_CONFIG_DIR="path/to/config"
```
填充`source.txt`任务表单（注意，需要在 Kaggle 页面**手动**确认参加竞赛）:
```
tweet-sentiment-extraction
us-patent-phrase-to-phrase-matching
...
```
运行:
```
uv run main.py
```

### 底层

`utils/chat.py`: 模型体

`utils/nodes.py`: 核心流程

`utils/prompts.py`: 提示词

`design.py`: LangGraph 图结构设计

`tools/tools.py`: 可调用工具

`tools/summary`: 后处理例程

## 展望

并发化

目前实现了粗略的单任务内工作记忆，考虑加入跨任务高级记忆

对任务轨迹的定义与存储随之应当完善

在更复杂的原始任务上进行测试
