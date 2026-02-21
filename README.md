# 基于 OpenEvolve 的机器学习任务自动化方案

## 日志
v1.0.2(2026/02/21):
- 修正了 `logging`, 遵循命名空间树的逻辑
- 多岛屿测试，初始化将同一种子 `init.py` 播撒到所有岛屿

v1.0.1(2026/02/20):
- 新增支持**跨任务**并发
  - 在 `main.py` 入口处设置并发
  - 为每个任务的 `OpenEvolve` 类初始化独立的 `logger`，调整各模块 `logging` 逻辑，避免 `logging` 串扰，且保持 `logging` 详尽，方便后续开发
  - 在组件中，可以通过选择全局 `logger` (无输出)和 `self.logger` (输出)来决定输出 logging 的内容
- 优化评分逻辑，设置分数分段自适应归一化逻辑
- ```python
  def normalize_score(self, raw_score: Any) -> float:
        """
        修复后的归一化逻辑：
        1. 严格拦截错误哨兵值。
        2. 确保在切换点连续且全局单调。
        3. 区分 HIB 和 LIB 逻辑。
        """
        # --- 1. 哨兵值与非法值拦截 ---
        # 显式识别失败状态，直接返回最低惩罚分
        if raw_score is None: return -1e9
        
        val = raw_score
        if isinstance(raw_score, dict):
            val = raw_score.get('score', next(iter(raw_score.values())))

        try:
            x = float(val)
        except (ValueError, TypeError): 
            return -1e9

        # 如果是框架定义的失败哨兵值，直接返回，不参与后续计算
        if x <= -1e8: 
            return -1e9
            
        if math.isnan(x) or math.isinf(x): 
            return -1e9

        # --- 2. 归一化计算 ---
        if self.higher_is_better:
            # 目标：将 (-inf, +inf) 映射到 (-inf, 1.0)
            # 使用分段连续函数
            if x <= 1.0:
                return x  # 0.9 还是 0.9
            else:
                # 对于 > 1 的部分，使用平滑对数压缩并平移，确保从 1.0 开始连续增长
                # formula: 1.0 + log10(x) / (1.0 + log10(x)) -> 这个不妥，依然有上限
                # 简单平滑处理：1.0 + (x-1)/(x) 确保单调递增且大于1
                return 1.0 + (math.log10(x) / (1.0 + math.log10(x)))
        else:
            # LIB: 越小越好 (Loss)。目标：x=0 -> 1.0, x=+inf -> 0.0
            # 使用 1 / (1 + x) 的变体，但在 x < 0 时需特殊处理
            y = float(x)
            if y < 0:
                # 如果 Loss 出现负数（不常见但需健壮），分数值应 > 1.0
                return 1.0 + abs(y) / (1.0 + abs(y))
            else:
                # 标准 LIB 映射：0 -> 1.0, 1 -> 0.5, 10 -> 0.09, 100 -> 0.01
                # 为了对抗大量级 Loss，使用对数平滑映射
                if y <= 1.0:
                    return 1.0 - (y * 0.5) # 0->1.0, 1->0.5 线性过渡
                else:
                    # y > 1 时使用对数压缩，接续 0.5 这个点
                    # 1.0 / (1.0 + log10(1 + y)) 这种形式更稳
                    return 0.5 / (math.log10(y) + 1.0)
  ```
- 入口简洁化，输入内容为
  - `package`: `competition/` 下的任务包（你需要把任务包放到该指定目录下）
  - `max_concurrent`: 最大**跨任务**并发数
   
v1.0.0(2026/02/20):
- 调整 `openevolve` 对接自动化机器学习任务构建

## Quick Start

从 AutoTask 中获取任务包，放入 `competition/xxx` 下

在 `main.py` 中指定名称 `TASK = "xxx"` 

运行 `main.py`
