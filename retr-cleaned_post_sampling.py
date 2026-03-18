import re
import random
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

########################################
# 配置
########################################

wg = "compressed"

ROOT = Path(f"retrieved/mlebench-modality-desc2desc-{wg}")

MAX_KEEP = 3
TEMPERATURE = 0.7
MMR_LAMBDA = 0.7

WORKERS = 8
SEED = 42

random.seed(SEED)

vote_pattern = re.compile(r"vote:(\d+)")

########################################
# vote
########################################

def get_vote(file):

    m = vote_pattern.search(file.name)

    if m:
        return int(m.group(1))

    return 1


########################################
# 读取 md
########################################

def read_md(path):

    try:
        return path.read_text(errors="ignore")
    except:
        return ""


########################################
# text hash
########################################

def text_hash(path):

    text = read_md(path)

    return hashlib.md5(text.encode()).hexdigest()


########################################
# 去重
########################################

def deduplicate(files):

    seen = {}
    result = []

    for f in files:

        h = text_hash(f)

        if h not in seen:
            seen[h] = f
            result.append(f)

    return result


########################################
# similarity (Jaccard token)
########################################

def similarity(f1, f2):

    t1 = set(read_md(f1).split())
    t2 = set(read_md(f2).split())

    if not t1 or not t2:
        return 0

    return len(t1 & t2) / len(t1 | t2)


########################################
# MMR selection
########################################

def mmr_select(candidates, votes, k):

    selected = []

    while len(selected) < k and candidates:

        best = None
        best_score = -1

        for c in candidates:

            relevance = votes[c]

            diversity = 0

            if selected:
                diversity = max(similarity(c, s) for s in selected)

            score = MMR_LAMBDA * relevance - (1 - MMR_LAMBDA) * diversity

            if score > best_score:
                best_score = score
                best = c

        selected.append(best)
        candidates.remove(best)

    return selected


########################################
# temperature weight
########################################

def temp_weights(files):

    votes = [get_vote(f) for f in files]

    weights = [v ** (1 / TEMPERATURE) for v in votes]

    return dict(zip(files, weights))


########################################
# 选择 solution
########################################

def select_solutions(files):

    if len(files) <= MAX_KEEP:
        return files

    files = sorted(files, key=get_vote, reverse=True)

    top1 = files[0]

    rest = files[1:]

    weights = temp_weights(rest)

    sampled = random.sample(rest, min(len(rest), 10))

    votes = {f: weights[f] for f in sampled}

    mmr = mmr_select(sampled, votes, MAX_KEEP - 1)

    keep = [top1] + mmr

    return keep[:MAX_KEEP]


########################################
# 处理一个任务
########################################

def process_task(task_dir):

    all_files = [
        f for f in task_dir.iterdir()
        if f.suffix == ".md"
    ]

    if not all_files:
        return
    
    tar = [
        f for f in all_files
        if f.name.endswith(f"__{wg}.md")
    ]

    files = deduplicate(tar)

    keep = select_solutions(tar)

    for f in all_files:
        if f not in keep:
            f.unlink()


########################################
# 收集任务
########################################

def collect_tasks():

    tasks = []

    for modality in ROOT.iterdir():

        if not modality.is_dir():
            continue

        for query_task in modality.iterdir():

            if not query_task.is_dir():
                continue

            for retrieved_task in query_task.iterdir():

                if retrieved_task.is_dir():
                    tasks.append(retrieved_task)

    return tasks

########################################
# 主程序
########################################

def main():

    tasks = collect_tasks()

    print("Total tasks:", len(tasks))

    with ThreadPoolExecutor(WORKERS) as ex:
        ex.map(process_task, tasks)

    print("Done")


if __name__ == "__main__":
    main()