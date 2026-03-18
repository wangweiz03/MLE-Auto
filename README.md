# 检索与整合

## 文件

`mlebench`: 存储 MLE-bench 全集 descriptions
- 75*3, description, cleaned, summed 3 个版本


`raw`: 存储历史积累
- 422 个其他 Competitions, 描述信息 description, cleaned, summed 3 个版本；解答 ipynb, md, codeblock.md, compressed.md 4 个版本
  - 422 个的爬取逻辑：取 vote 榜单前 10，要求金牌且 vote>15
  
`retrieved`: 检索结果包
- 建议用 desc2desc 的版本

`.py`: 脚本，用于从 `raw` `mlebench` 中提取内容
- `newtrievex.py` 最新检索管线

## 最新检索管线

```
mlebench/summed_*.txt (query，经过清洗，简洁)
        ↓
embedding
        ↓
raw/*/summed.txt (key descriptions)
        ↓
top7 tasks
        ↓
收集这些 task 下所有 notebooks
        ↓
复制到：
retrieved/mlebench-desc2desc-summed/{query}/{key}/
```

---

## DEPRECATED

`raw/` 里存有完整的初始文件，作为起始+备份，包含 `description.txt, cleaned.txt, .ipynb, .md, __compressed.md`

- 先用 `nb2md.py`, `desclean.py` 处理

- 再用 `categorize.py` 按 模态 或 模态-任务类型 进行分发，分发内容可调，如只分发 `__compressed.md`

- 再用 `retrievex.py` 进行语义检索匹配，得到 Top-K notebooks

## 清洗 (`desclean.py`)

清洗 description，得到 `cleaned.txt`

- 去除 Dataset 信号

- 按长横线切分

- 去除典型大块噪声

- 去除细碎噪点

- 可修改上述规则，重新运行，得到新的 `cleaned.txt`

notebooks 使用 LLM 进行压缩

## 检索 (`retrievex.py`)

基于 description 进行检索匹配

### 在 `mlebench-modality`

读取 `mlebench-modality/{modality}/description_{comp}.txt`

#### 策略 A

在 `raw-modality/{modality}/*/cleaned.txt` 中建立 向量索引

用 RAG（Embedding + 相似度检索） 找到最相似 Top-`TOPK`

在 `retrieved/` 中生成结果目录

复制对应任务文件夹

最终得到:

```
mlebench-modality-desc2desc
 ├── Audio
 │   ├── freesound-audio-tagging-2019
 │   │   ├── description_freesound-audio-tagging-2019.txt
 │   │   ├── bengaliai-speech
 │   │   ├── mlsp-2013-birds
 │   │   ├── ...
 │   │
 │   ├── mlsp-2013-birds
 │   │   ├── description_mlsp-2013-birds.txt
 │   │   ├── taskA
 │   │   ├── taskB
 │   │   └── ...
 │
 ├── Image
 ├── Tabular
 ├── Text
 ├── Time-Series
 └── Video
```

#### 策略 B

聚集 `raw-modality/{modality}/*/*.md` ，建立 向量索引

用 RAG（Embedding + 相似度检索） 找到最相似 Top-`TOPK` notebooks

```
mlebench-modality-desc2note
 ├── Audio
 │   ├── freesound-audio-tagging-2019
 │   │   ├── description_freesound-audio-tagging-2019.txt
 │   │   ├── notebook1.md
 │   │   ├── notebook2.md
 │   │   ├── ...
 │   │
 │   ├── mlsp-2013-birds
 │   │   ├── description_mlsp-2013-birds.txt
 │   │   ├── notebook1.md
 │   │   ├── notebook2.md
 │   │   └── ...
 │
 ├── Image
 ├── Tabular
 ├── Text
 ├── Time-Series
 └── Video
```



## 采样 `notebook` (`sampler.py`)

对于每个 `mlebench-topK-notebooks`:

- 若 notebooks ≤ `MAX_KEEP`: 全部保留

- 若 notebooks > `MAX_KEEP`

  - 保留 Top1 vote（保证质量）
  
  - Temperature sampling 再选 `MAX_KEEP-1` 个（保证多样性）
  
  - Hash 去重（避免同一方案变体）

