import asyncio
import sys

from utils.state import AgentState
from design import Graph
from datetime import datetime
from utils.task import Task
from utils.nodes import NodeExecutor

MAX_CONCURRENT = 4
NAME = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-glm5_mlebench"

def summarize(tasks):
    """
    Generate final summary of all processed competitions.

    Args:
        tasks: list[dict]  所有任务结果
        executor: NodeExecutor (用于调用原来的工具函数)
    """

    print("\n" + "="*60)
    print("FINAL SUMMARY PHASE")
    print("="*60)

    successful = [task for task in tasks if task["success"]]
    failed = [task for task in tasks if not task["success"]]

    with open(f"outputs/{NAME}/summary.txt", "w") as file:
        print(f"\nSuccessful competitions ({len(successful)}):")
        file.write(f"\nSuccessful competitions ({len(successful)}):\n")

        for task in successful:
            print(f"  - {task['name']}")
            file.write(f"  - {task['name']}\n")

        print(f"\nFailed competitions ({len(failed)}):")
        file.write(f"\nFailed competitions ({len(failed)}):\n")

        for task in failed:

            errors = ", ".join(task["errors"]) if task["errors"] else "Unknown error"

            print(f"  - {task['name']}: {errors}")
            file.write(f"  - {task['name']}: {errors}\n")
        
async def run_competition(comp):

    agent = AgentState({"messages": []})

    app = Graph(
        batch_name=NAME,
        competition=comp
    ).compile()

    result = await app.ainvoke(agent)
    
    return result["task_result"]


async def main():

    with open("source.txt") as f:

        competitions = [
            Task(
                name = line.strip(), retry = 2, success = False,
                download = False, copy = False, web_info = False, 
                perceive = False, describe = False, gen_prep = False, 
                metric = False, prepare = False,
                prepares = [], errors = []
            )
            for line in list(set(f)) if line.strip() and not line.startswith('#')
        ]

    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def worker(comp):

        async with sem:

            return await run_competition(comp)

    tasks = [worker(c) for c in competitions]

    results = await asyncio.gather(*tasks)
    
    summarize(results)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(f"Main crashed: {e}", file=sys.stderr)
    finally:
        sys.stdout.flush()
        sys.stderr.flush()