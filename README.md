# Kaggle Competition 基础设施

## 获取大批量 Kaggle Competitions

通过 MetaKaggle 即可获取 Competitions 名称及其丰富元数据，条目逾万 **（10912）** 。

## `click_and_participate.py`自动点击参赛

若需要下载 Kaggle Competition 的数据集，必须先手动点击参赛，对于规模化任务获取非常不方便。因此，基于 `selenium` 构建了自动点击的流程，登陆账号，等待自动点击完成，后续即可自由调用 API 进行下载。

目前已点击 **8843** 个任务，占比 **81%**。

## `category.csv`提取任务模态

利用 LLM 总结上述上万条 Kaggle Competitions 的模态及任务类型，方便后续使用。

## `scrape_gold_notebooks.py`自动爬取所需高质量人类解答

以 Competition 名称为入口，爬取其对应的人类解答 notebooks。爬取策略可通过修改代码实现自定义。根据不同策略爬取的结果，发现
- 存在 notebook 的 Competition 共 **3636** 条，占比 **33%**；
- 最新策略为根据 vote 排序，考察 vote top10 notebooks，只爬取其中 金牌 且 vote>15 的任务，共 **422** 条，占比 **4%**。

## `scrape_leaderboards.py`自动爬取竞赛对应榜单