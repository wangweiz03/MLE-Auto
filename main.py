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

TASK = "prepared"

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
    log_level: Optional[str] = "INFO"
    iterations: Optional[int] = None
    target_score: Optional[float] = None

async def main_async() -> int:
    
    """
    Main asynchronous entry point with competition batch processing
    """
    # 1. 定位竞争任务目录
    competitions_root = Path(__file__).parent.resolve() / "competitions" / TASK
    if not competitions_root.exists():
        print(f"Error: competitions directory not found at {competitions_root}")
        return 1

    comp_ids = sorted([d for d in os.listdir(competitions_root) 
                       if os.path.isdir(competitions_root / d)])
    
    for comp_id in comp_ids:
        print(f"\n{'='*20} Processing Competition: {comp_id} {'='*20}")
        
        base = competitions_root / comp_id
        
        # 2. 构造当前任务的代理参数 (ArgsProxy)
        # 根据你的目录结构：evo/init.py, utils/evaluator.py, utils/config.yaml
        session_name = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        args = ArgsProxy(
            initial_program=str(base / "evo/init.py"),
            evaluation_file=str(base / "utils/metric.py"),
            config=str(base / "utils/config.yaml"),
            output=str(base / "evo" / session_name), # 输出结果存放在 evo 目录下
            api_base=None,            # 默认使用 YAML 中的配置
            primary_model=None,
            secondary_model=None,
            checkpoint=None,          # 如果需要断点续传，可在此指定路径
            log_level="INFO",
            iterations=None,          # 默认使用 YAML 中的 max_iterations
            target_score=None
        )

        # 3. 文件存在性检查
        if not os.path.exists(args.initial_program):
            print(f"Skipping {comp_id}: Initial program '{args.initial_program}' not found")
            continue

        if not os.path.exists(args.evaluation_file):
            print(f"Skipping {comp_id}: Evaluation file '{args.evaluation_file}' not found")
            continue

        # 4. 执行演化逻辑
        try:
            with open(args.config, "r", encoding="utf-8") as file:
                data = yaml.safe_load(file)
            data["evaluator"]["y_true"] = str(base / "data/private/test_answer.csv")
            data["evaluator"]["public_root"] = str(base / "data/public")
            with open(args.config, "w", encoding="utf-8") as file:
                yaml.dump(data, file, allow_unicode=True, sort_keys=False)
                
            # 加载 YAML 配置
            config = load_config(args.config)

            # 初始化控制中心
            openevolve = OpenEvolve(
                initial_program_path=args.initial_program,
                evaluation_file=args.evaluation_file,
                config=config,
                output_dir=args.output,
            )

            # 设置日志级别
            if args.log_level:
                logging.getLogger().setLevel(getattr(logging, args.log_level))

            # 运行演化流程
            best_program = await openevolve.run(
                iterations=args.iterations,
                target_score=args.target_score,
                checkpoint_path=args.checkpoint,
            )

            # 输出结果总结
            if best_program:
                print(f"\n[{comp_id}] Evolution complete!")
                for name, value in best_program.metrics.items():
                    # Handle mixed types: format numbers as floats, others as strings
                    if isinstance(value, (int, float)):
                        print(f"  {name}: {value:.4f}")
                    else:
                        print(f"  {name}: {value}")
            else:
                print(f"\n[{comp_id}] Evolution finished but no valid program found.")

        except Exception as e:
            print(f"Error processing competition '{comp_id}': {str(e)}")
            traceback.print_exc()
            # 继续下一个竞争任务，不因为一个任务失败而停止整个循环
            continue

    return 0


def main() -> int:
    return asyncio.run(main_async())

if __name__ == "__main__":
    sys.exit(main())
    
    
    
    

# python openevolve-run.py examples/function_minimization/initial_program.py \
#   examples/function_minimization/evaluator.py \
#   --config examples/function_minimization/config.yaml \
#   --iterations 50
# ```