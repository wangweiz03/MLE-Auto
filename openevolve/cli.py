import argparse
import asyncio
import logging
import os
import sys
from typing import Dict, List, Optional
from pathlib import Path
from dataclasses import dataclass
import traceback
from datetime import datetime
import yaml

from openevolve import OpenEvolve
from openevolve.config import Config, load_config

logger = logging.getLogger(__name__)

@dataclass
class ArgsProxy:
    initial_program: str
    evaluation_file: str
    config: str
    output: str
    api_base: Optional[str] = None
    primary_model: Optional[str] = None
    secondary_model: Optional[str] = None
    checkpoint: Optional[str] = None
    log_level: Optional[str] = "DEBUG"
    iterations: Optional[int] = None
    target_score: Optional[float] = None

async def run_single_competition(comp_id: str, competitions_root: Path, semaphore: asyncio.Semaphore):
    """
    使用信号量控制并发的任务执行函数
    """
    async with semaphore:  # 只有获取到信号量锁的任务才能继续执行
        print(f"\n{'='*20} Task Started: {comp_id} {'='*20}")
        base = competitions_root / comp_id
        
        # 1. 准备路径和配置
        session_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_path = base / "evo" / session_name
        output_path.mkdir(parents=True, exist_ok=True)

        config = load_config(str(base / "utils/config.yaml"))
        config.evaluator.y_true = str(base / "data/private/test_answer.csv")
        config.evaluator.public_root = str(base / "data/public")
        config.log_dir = str(output_path / "logs")
        
        try:
            openevolve = OpenEvolve(
                initial_program_path=str(base / "evo/init.py"),
                evaluation_file=str(base / "utils/metric.py"),
                config=config,
                output_dir=str(output_path),
            )

            # 运行演化
            best_program = await openevolve.run()
            
            if best_program:
                print(f"✅ [{comp_id}] Finished. Score: {best_program.metrics.get('combined_score', 'N/A')}")
            return f"{comp_id}: Success"
        except Exception as e:
            print(f"❌ [{comp_id}] Failed: {str(e)}")
            traceback.print_exc()
            return f"{comp_id}: Error"

async def main_async(package: str, max_concurrent: int=1) -> int:
    """
    带信号量控制的并发版 main_async
    """
    competitions_root = Path(__file__).parent.parent.resolve() / "competitions" / package
    if not competitions_root.exists():
        print(f"Error: {competitions_root} not found")
        return 1

    comp_ids = sorted([d for d in os.listdir(competitions_root) 
                       if os.path.isdir(competitions_root / d)])

    # 1. 初始化信号量
    semaphore = asyncio.Semaphore(max_concurrent)

    # 2. 创建任务列表，将信号量传递进去
    tasks = []
    for comp_id in comp_ids:
        if not (competitions_root / comp_id / "evo/init.py").exists():
            continue
        # 将 semaphore 作为参数传入
        tasks.append(run_single_competition(comp_id, competitions_root, semaphore))

    if not tasks:
        print("No valid competitions found.")
        return 1

    print(f"🚀 Starting {len(tasks)} tasks with max concurrency = {max_concurrent}...")

    # 3. 并发执行
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    print("\n" + "="*50)
    print("All tasks completed. Summary:")
    for res in results:
        print(f" - {res}")
    
    return 0


def main(package: str, max_concurrent: int=1) -> int:
    return asyncio.run(main_async(package=package, max_concurrent=max_concurrent))