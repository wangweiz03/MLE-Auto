import os
import json
import shutil
import time
from pathlib import Path

import numpy as np
import faiss
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv


############################################
# 配置
############################################

load_dotenv(override=True)

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_API_BASE")

EMBED_MODEL = "qwen3-embedding-8b"

TOPK = 8
BATCH = 16

MAX_CHARS = 12000
MAX_LINES = 200

RETRY = 3

RETRIEVAL_MODE = "solution"

ROOT = Path(".")

QUERY_ROOT = ROOT / "mlebench-modality"
RAW_ROOT = ROOT / "raw-modality"
SOLUTION_ROOT = ROOT / "raw-modality"

wg = "compressed"

OUT_ROOT = ROOT / "retrieved" / f"mlebench-modality-desc2note-{wg}"

CACHE_DIR = ROOT / ".embedding_cache"
CACHE_DIR.mkdir(exist_ok=True)

MODALITIES = [
    "Audio",
    "Image",
    "Tabular",
    "Text",
    "Time-Series",
    "Video"
]


############################################
# API
############################################

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)


############################################
# utils
############################################

def read_text(path):

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    text = text.replace("\x00", " ")

    lines = text.splitlines()

    text = "\n".join(lines[:MAX_LINES])

    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]

    return text


############################################
# embedding
############################################

def embed_batch(texts):

    texts = [t[:MAX_CHARS] for t in texts]

    for _ in range(RETRY):

        try:

            resp = client.embeddings.create(
                model=EMBED_MODEL,
                input=texts
            )

            return [
                np.array(d.embedding, dtype=np.float32)
                for d in resp.data
            ]

        except Exception as e:

            print("Embedding retry:", e)

            time.sleep(2)

    raise RuntimeError("Embedding failed")


############################################
# cache
############################################

def load_cache(modality):

    path = CACHE_DIR / f"{modality}_{RETRIEVAL_MODE}.json"

    if path.exists():
        return json.loads(path.read_text())

    return {}


def save_cache(modality, cache):

    path = CACHE_DIR / f"{modality}_{RETRIEVAL_MODE}.json"

    path.write_text(json.dumps(cache))


############################################
# 构建 index
############################################

def build_index(modality):

    cache = load_cache(modality)

    texts = []
    keys = []
    paths = {}

    if RETRIEVAL_MODE == "task":

        root = RAW_ROOT / modality

        for task_dir in root.iterdir():

            cleaned = task_dir / "cleaned.txt"

            if not cleaned.exists():
                continue

            key = str(task_dir.resolve())

            paths[key] = task_dir

            if key not in cache:

                texts.append(read_text(cleaned))
                keys.append(key)

    else:

        root = SOLUTION_ROOT / modality

        for md in root.rglob(f"*__{wg}.md"):

            key = str(md.resolve())

            paths[key] = md

            if key not in cache:

                texts.append(read_text(md))
                keys.append(key)

    if texts:

        print("Embedding", len(texts), "docs")

        for i in tqdm(range(0, len(texts), BATCH)):

            batch = texts[i:i+BATCH]

            vecs = embed_batch(batch)

            for k, v in zip(keys[i:i+BATCH], vecs):

                cache[k] = v.tolist()

        save_cache(modality, cache)

    names = []
    vecs = []

    for k, v in cache.items():

        names.append(k)
        vecs.append(np.array(v, dtype=np.float32))

    vecs = np.vstack(vecs)

    faiss.normalize_L2(vecs)

    index = faiss.IndexFlatIP(vecs.shape[1])

    index.add(vecs)

    return index, names, paths


############################################
# retrieval
############################################

def retrieve(query, index, names):

    q = embed_batch([query])[0]

    q = q.reshape(1, -1)

    faiss.normalize_L2(q)

    scores, ids = index.search(q, TOPK)

    return [names[i] for i in ids[0]]


############################################
# main
############################################

def main():

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    for modality in MODALITIES:

        print("\n==========", modality, "==========")

        query_dir = QUERY_ROOT / modality
        out_dir = OUT_ROOT / modality

        out_dir.mkdir(exist_ok=True)

        index, names, paths = build_index(modality)

        for qfile in tqdm(list(query_dir.glob("cleaned_*.txt"))):

            comp = qfile.stem.replace("cleaned_", "")

            qtext = read_text(qfile)

            top = retrieve(qtext, index, names)

            target = out_dir / comp

            target.mkdir(exist_ok=True)

            shutil.copy(qfile, target / qfile.name)

            if RETRIEVAL_MODE == "task":

                for t in top:

                    src = paths.get(t)

                    if src is None:
                        continue

                    dst = target / src.name

                    if dst.exists():
                        shutil.rmtree(dst)

                    shutil.copytree(src, dst)

            else:

                for t in top:

                    src = paths.get(t)

                    if src is None:
                        continue

                    task_name = src.parent.name

                    task_dir = target / task_name

                    task_dir.mkdir(exist_ok=True)

                    cleaned_src = src.parent / "cleaned.txt"

                    cleaned_dst = task_dir / "cleaned.txt"

                    if cleaned_src.exists() and not cleaned_dst.exists():

                        shutil.copy(cleaned_src, cleaned_dst)

                    dst = task_dir / src.name

                    shutil.copy(src, dst)

    print("\nFinished retrieval")


if __name__ == "__main__":

    main()