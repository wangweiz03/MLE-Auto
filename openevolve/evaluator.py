"""
Evaluation system for OpenEvolve - Optimized for Class-based Metrics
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
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
# from functools import partial

import pandas as pd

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
    Evaluates programs by running them as subprocesses and scoring via a Metrics class.
    """

    def __init__(
        self,
        config: EvaluatorConfig = None,
        evaluation_file: str = None,
        llm_ensemble: Optional[LLMEnsemble] = None,
        prompt_sampler: Optional[PromptSampler] = None,
        database: Optional[ProgramDatabase] = None,
        suffix: Optional[str] = ".py"
    ):
        self.config = config
        self.evaluation_file = evaluation_file
        self.program_suffix = suffix
        self.llm_ensemble = llm_ensemble
        self.prompt_sampler = prompt_sampler
        self.database = database

        # 并发任务池
        self.task_pool = TaskPool(max_concurrency=config.parallel_evaluations)
        
        # 挂起附件存储（用于记录错误日志等）
        self._pending_artifacts: Dict[str, Dict[str, Union[str, bytes]]] = {}

        # 核心：加载以 Metrics 结尾的评价类
        self.metrics_instance = None
        self._load_metrics_class()

        logger.info(f"Initialized evaluator with {evaluation_file} (Metrics class mode)")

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
        """从文件中动态加载以 Metrics 结尾的类"""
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

            # 寻找 Metrics 类
            metrics_class = None
            for attr_name in dir(module):
                if attr_name.endswith("Metrics") and attr_name != "BaseMetrics":
                    attr = getattr(module, attr_name)
                    if isinstance(attr, type):
                        metrics_class = attr
                        break
            
            if metrics_class is None:
                raise AttributeError(f"No class ending with 'Metrics' found in {self.evaluation_file}")

            self.metrics_instance = metrics_class()
            self.evaluate_function = self.metrics_instance.evaluate
            logger.info(f"Loaded metrics class: {metrics_class.__name__}")
        except Exception as e:
            logger.error(f"Failed to load evaluation class: {str(e)}")
            raise

    async def evaluate_program(self, program_code: str, program_id: str = "") -> Dict[str, float]:
        """评估程序主入口（包含重试和 LLM 反馈逻辑）"""
        start_time = time.time()
        program_id_str = f" {program_id}" if program_id else ""
        artifacts_enabled = os.environ.get("ENABLE_ARTIFACTS", "true").lower() == "true"

        last_exception = None
        for attempt in range(self.config.max_retries + 1):
            with tempfile.NamedTemporaryFile(suffix=self.program_suffix, delete=False) as temp_file:
                temp_file.write(program_code.encode("utf-8"))
                temp_file_path = temp_file.name

            try:
                # 1. 直接评估（运行代码 + 计算指标）
                result = await self._direct_evaluate(temp_file_path)
                eval_result = self._process_evaluation_result(result)

                # 2. 如果开启了 LLM 反馈（对代码质量打分）
                if self.config.use_llm_feedback and self.llm_ensemble:
                    llm_result = await self._llm_evaluate(program_code, program_id=program_id)
                    llm_eval_result = self._process_evaluation_result(llm_result)
                    
                    # 混合分数计算 (70% 性能, 30% LLM 质量评价)
                    acc = eval_result.metrics.get("combined_score", 0.0)
                    llm_score = llm_eval_result.metrics.get("llm_average", 0.0)
                    eval_result.metrics["combined_score"] = acc * 0.7 + llm_score * 0.3

                # 3. 记录结果
                if artifacts_enabled and program_id and eval_result.has_artifacts():
                    if program_id not in self._pending_artifacts:
                        self._pending_artifacts[program_id] = {}
                    self._pending_artifacts[program_id].update(eval_result.artifacts)

                logger.info(f"Evaluated{program_id_str} in {time.time()-start_time:.2f}s: {format_metrics_safe(eval_result.metrics)}")
                return eval_result.metrics

            except asyncio.TimeoutError:
                logger.warning(f"Timeout for{program_id_str}")
                return {"combined_score": 0.0, "timeout": 1.0}
            except Exception as e:
                last_exception = e
                logger.warning(f"Attempt {attempt+1} failed: {str(e)}")
                if attempt < self.config.max_retries:
                    await asyncio.sleep(1.0)
            finally:
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)

        logger.error(f"All retries failed for{program_id_str}. Last error: {str(last_exception)}")
        return {"combined_score": 0.0, "error": 1.0}

    async def _direct_evaluate(self, program_path: str) -> EvaluationResult:
        """
        执行子进程运行 LLM 代码，并读取生成的 CSV 进行打分
        """
        unique_id = uuid.uuid4().hex[:8]
        temp_out = Path(tempfile.gettempdir()) / f"sub_{unique_id}.csv"
        
        try:
            # A. 运行 LLM 代码
            async def run_code():
                env = os.environ.copy()
                env["PUBLIC_ROOT"] = self.config.public_root
                env["SUBMISSION_PATH"] = str(temp_out)
                process = await asyncio.create_subprocess_exec(
                    sys.executable, program_path,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await process.communicate()
                if process.returncode != 0:
                    raise RuntimeError(f"Runtime Error: {stderr.decode()}")

            await asyncio.wait_for(run_code(), timeout=self.config.timeout)

            # B. 读取并评价
            if not temp_out.exists():
                return EvaluationResult(metrics={"combined_score": 0.0}, artifacts={"error": "No submission generated"})

            y_true_df = pd.read_csv(self.config.y_true)
            y_pred_df = pd.read_csv(temp_out)
            loop = asyncio.get_event_loop()
            
            # 使用 partial 显式传递 y_pred
            # eval_call = partial(self.metrics_instance.evaluate, y_true=y_true_df, y_pred=y_pred_df)
            # score = await loop.run_in_executor(None, eval_call)
            score = await loop.run_in_executor(
                None, 
                lambda: self.metrics_instance.evaluate(y_true=y_true_df, y_pred=y_pred_df)
            )

            return EvaluationResult(metrics={"combined_score": float(score)})

        finally:
            if temp_out.exists():
                os.remove(temp_out)

    def _process_evaluation_result(self, result: Any) -> EvaluationResult:
        if isinstance(result, dict):
            return EvaluationResult.from_dict(result)
        return result if isinstance(result, EvaluationResult) else EvaluationResult(metrics={"error": 0.0})

    async def _llm_evaluate(self, program_code: str, program_id: str = "") -> EvaluationResult:
        """（保留功能）调用 LLM 对代码进行主观打分"""
        if not self.llm_ensemble: return EvaluationResult(metrics={})
        try:
            prompt = self.prompt_sampler.build_prompt(
                current_program=program_code, template_key="evaluation"
            )
            responses = await self.llm_ensemble.generate_all_with_context(
                prompt["system"], [{"role": "user", "content": prompt["user"]}]
            )
            
            # 简单的正则提取 JSON 打分
            avg_score = 0.0
            valid_responses = 0
            for resp in responses:
                match = re.search(r'"score":\s*(\d+\.?\d*)', resp)
                if match:
                    avg_score += float(match.group(1))
                    valid_responses += 1
            
            final_llm_avg = (avg_score / valid_responses) if valid_responses > 0 else 0.0
            return EvaluationResult(metrics={"llm_average": final_llm_avg})
        except:
            return EvaluationResult(metrics={})

    async def evaluate_multiple(self, programs: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        tasks = [self.task_pool.create_task(self.evaluate_program, code, pid) for code, pid in programs]
        return await asyncio.gather(*tasks)