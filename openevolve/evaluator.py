"""
Evaluation system for OpenEvolve - Optimized for Adaptive & Robust Metrics
"""

import asyncio
import importlib.util
import json
import logging
import os
import sys
import tempfile
import time
import uuid
import re
import math
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np

from openevolve.config import EvaluatorConfig
from openevolve.database import ProgramDatabase
from openevolve.evaluation_result import EvaluationResult
from openevolve.llm.ensemble import LLMEnsemble
from openevolve.prompt.sampler import PromptSampler
from openevolve.utils.async_utils import TaskPool
from openevolve.utils.format_utils import format_metrics_safe

logger = logging.getLogger(__name__)

class Evaluator:
    """
    Evaluates programs with adaptive normalization and robust error handling.
    Maintains full compatibility with OpenEvolve framework components.
    """

    def __init__(
        self,
        config: EvaluatorConfig = None,
        evaluation_file: str = None,
        llm_ensemble: Optional[LLMEnsemble] = None,
        prompt_sampler: Optional[PromptSampler] = None,
        database: Optional[ProgramDatabase] = None,
        suffix: Optional[str] = ".py",
        logger = None
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.program_suffix = suffix
        self.llm_ensemble = llm_ensemble
        self.prompt_sampler = prompt_sampler
        self.database = database
        if logger:
            # 关键：创建一个名为 "Task_ID.ParallelController" 的 logger
            self.logger = logging.getLogger(f"{logger.name}.{__name__}")
        else:
            self.logger = logging.getLogger(__name__)

        # 核心：并发任务池（保留）
        self.task_pool = TaskPool(max_concurrency=config.parallel_evaluations)
        
        # 挂起附件存储（保留）
        self._pending_artifacts: Dict[str, Dict[str, Union[str, bytes]]] = {}

        # 核心状态
        self.metrics_instance = None
        self.higher_is_better = True 
        self._load_metrics_class()

        self.logger.info(f"Initialized adaptive evaluator with {evaluation_file}")
        
    def get_pending_artifacts(self, program_id: str) -> Optional[Dict[str, Union[str, bytes]]]:
        """
        Get and clear pending artifacts for a program
        Args:
            program_id: Program ID
        Returns:
            Artifacts dictionary or None if not found
        """
        return self._pending_artifacts.pop(program_id, None)
    
    def _load_metrics_class(self) -> None:
        """从文件中动态加载以 Metrics 结尾的类，并提取方向属性"""
        if not os.path.exists(self.evaluation_file):
            raise ValueError(f"Evaluation file {self.evaluation_file} not found")

        try:
            eval_dir = os.path.dirname(os.path.abspath(self.evaluation_file))
            if eval_dir not in sys.path:
                sys.path.insert(0, eval_dir)

            module_name = f"eval_module_{uuid.uuid4().hex[:8]}"
            spec = importlib.util.spec_from_file_location(module_name, self.evaluation_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            metrics_class = None
            for attr_name in dir(module):
                if attr_name.endswith("Metrics") and attr_name != "BaseMetrics":
                    attr = getattr(module, attr_name)
                    if isinstance(attr, type):
                        metrics_class = attr
                        break
            
            if metrics_class is None:
                raise AttributeError(f"No Metrics class found in {self.evaluation_file}")

            self.metrics_instance = metrics_class()
            # 自动识别评估方向
            self.higher_is_better = getattr(self.metrics_instance, 'higher_is_better', True)
            self.evaluate_function = self.metrics_instance.evaluate
            self.logger.info(f"Loaded {metrics_class.__name__}. Higher_is_better: {self.higher_is_better}")
        except Exception:
            self.logger.error(f"Failed to load evaluation class:\n{traceback.format_exc()}")
            raise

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

    async def evaluate_program(self, program_code: str, program_id: str = "") -> Dict[str, float]:
        """评估程序主入口（保留原有的 attempt 和 LLM 反馈逻辑）"""
        start_time = time.time()
        program_id_str = f" {program_id}" if program_id else ""
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"

        last_exception = None
        for attempt in range(self.config.max_retries + 1):
            temp_file_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=self.program_suffix, delete=False) as tf:
                    tf.write(program_code.encode("utf-8"))
                    temp_file_path = tf.name

                # 1. 物理评估（运行子进程）
                result = await self._direct_evaluate(temp_file_path)
                eval_result = self._process_evaluation_result(result)
                
                # 2. 归一化处理
                raw_data = eval_result.metrics.get("raw_score", -1e9)
                perf_score = self.normalize_score(raw_data)

                # 如果评估彻底失败，跳过混合直接进入下一次尝试或返回错误
                if perf_score <= -1e8:
                    if artifacts_enabled and program_id:
                        self._pending_artifacts.setdefault(program_id, {}).update(eval_result.artifacts)
                    raise RuntimeError("Evaluation returned invalid score")

                # 3. LLM 反馈逻辑（保持 70/30 权重）
                combined_score = perf_score
                if self.config.use_llm_feedback and self.llm_ensemble:
                    llm_res = await self._llm_evaluate(program_code, program_id=program_id)
                    llm_eval_res = self._process_evaluation_result(llm_res)
                    llm_raw = llm_eval_res.metrics.get("llm_average", 0.5)
                    
                    # 归一化 LLM 分数 (假设 LLM 默认打分 0-10 或 0-1)
                    llm_norm = llm_raw / 10.0 if llm_raw > 1.0 else max(0.0, llm_raw)
                    combined_score = perf_score * 0.7 + llm_norm * 0.3

                # 构建返回指标字典
                final_metrics = {"combined_score": combined_score}
                if isinstance(raw_data, dict):
                    final_metrics.update({f"raw_{k}": v for k, v in raw_data.items()})
                else:
                    final_metrics["raw_performance"] = raw_data

                # 4. 记录 Artifacts
                if artifacts_enabled and program_id:
                    self._pending_artifacts.setdefault(program_id, {}).update(eval_result.artifacts)

                self.logger.info(f"Evaluated{program_id_str} in {time.time()-start_time:.2f}s: Combined={combined_score:.4f}")
                return final_metrics

            except Exception as e:
                last_exception = e
                self.logger.warning(f"Attempt {attempt+1} failed for{program_id_str}: {str(e)}")
                if attempt < self.config.max_retries:
                    await asyncio.sleep(1.0)
            finally:
                if temp_file_path and os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)

        self.logger.error(f"All retries failed for{program_id_str}. Last error: {str(last_exception)}")
        return {"combined_score": -1e9, "error": 1.0}

    async def _direct_evaluate(self, program_path: str) -> EvaluationResult:
        """运行子进程并调用 Metrics 类，增强了错误信息的捕获"""
        unique_id = uuid.uuid4().hex[:8]
        temp_out = Path(tempfile.gettempdir()) / f"sub_{unique_id}.csv"
        artifacts = {"stdout": "", "stderr": "", "traceback": ""}
        
        try:
            env = os.environ.copy()
            env["PUBLIC_ROOT"] = self.config.public_root
            env["SUBMISSION_PATH"] = str(temp_out)

            process = await asyncio.create_subprocess_exec(
                sys.executable, program_path,
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )

            try:
                stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=self.config.timeout)
                artifacts["stdout"] = stdout.decode(errors='replace')
                artifacts["stderr"] = stderr.decode(errors='replace')
                
                if process.returncode != 0:
                    return EvaluationResult(metrics={"raw_score": -1e9}, artifacts=artifacts)
            except asyncio.TimeoutError:
                process.kill()
                artifacts["error"] = "Execution Timeout"
                return EvaluationResult(metrics={"raw_score": -1e9}, artifacts=artifacts)

            if not temp_out.exists():
                artifacts["error"] = "No CSV output from program"
                return EvaluationResult(metrics={"raw_score": -1e9}, artifacts=artifacts)

            # 读取并计算指标
            y_true_df = pd.read_csv(self.config.y_true)
            y_pred_df = pd.read_csv(temp_out)
            
            loop = asyncio.get_event_loop()
            try:
                # 兼容 evaluate(y_true, y_pred) 调用
                score = await loop.run_in_executor(
                    None, 
                    lambda: self.metrics_instance.evaluate(y_true=y_true_df, y_pred=y_pred_df)
                )
                return EvaluationResult(metrics={"raw_score": score}, artifacts=artifacts)
            except Exception:
                artifacts["traceback"] = traceback.format_exc()
                return EvaluationResult(metrics={"raw_score": -1e9}, artifacts=artifacts)

        finally:
            if temp_out.exists():
                os.remove(temp_out)

    def _process_evaluation_result(self, result: Any) -> EvaluationResult:
        """保留原有的结果转换逻辑"""
        if isinstance(result, dict):
            return EvaluationResult.from_dict(result)
        return result if isinstance(result, EvaluationResult) else EvaluationResult(metrics={"error": -1e9})

    async def _llm_evaluate(self, program_code: str, program_id: str = "") -> EvaluationResult:
        """增强的代码质量打分解析逻辑"""
        if not self.llm_ensemble: return EvaluationResult(metrics={})
        try:
            prompt = self.prompt_sampler.build_prompt(current_program=program_code, template_key="evaluation")
            responses = await self.llm_ensemble.generate_all_with_context(
                prompt["system"], [{"role": "user", "content": prompt["user"]}]
            )
            
            scores = []
            for resp in responses:
                # 更加健壮的正则，支持各种 JSON 格式变化
                match = re.search(r'"score":\s*"?(\d+\.?\d*)"?', resp)
                if match:
                    scores.append(float(match.group(1)))
            
            # 如果 LLM 解析完全失败，给予中等分数 0.5，避免直接抛弃该个体
            avg = sum(scores) / len(scores) if scores else 0.5
            return EvaluationResult(metrics={"llm_average": avg})
        except Exception:
            return EvaluationResult(metrics={"llm_average": 0.5})