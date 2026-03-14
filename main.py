from utils.state import AgentState
from design import Graph
from datetime import datetime
from utils.task import Task
import asyncio

MAX_CONCURRENT = 4
NAME = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-glm5-image"

async def run_competition(comp, retry):

    agent = AgentState({"messages": []})

    app = Graph(
        batch_name=NAME,
        competition=comp
    ).compile()

    await app.ainvoke(agent)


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

            await run_competition(comp, retry=2)

    tasks = [worker(c) for c in competitions]

    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())