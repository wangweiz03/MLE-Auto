import os
import shutil
from tqdm import tqdm
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity


lite = """aerial-cactus-identification
aptos2019-blindness-detection
denoising-dirty-documents
detecting-insults-in-social-commentary
dog-breed-identification
dogs-vs-cats-redux-kernels-edition
histopathologic-cancer-detection
jigsaw-toxic-comment-classification-challenge
leaf-classification
mlsp-2013-birds
new-york-city-taxi-fare-prediction
nomad2018-predict-transparent-conductors
plant-pathology-2020-fgvc7
random-acts-of-pizza
ranzcr-clip-catheter-line-classification
siim-isic-melanoma-classification
spooky-author-identification
tabular-playground-series-dec-2021
tabular-playground-series-may-2022
text-normalization-challenge-english-language
text-normalization-challenge-russian-language
the-icml-2013-whale-challenge-right-whale-redux""".split("\n")


# =========================
# 环境变量
# =========================

load_dotenv(override=True)

API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_API_BASE")
EMBED_MODEL = "qwen3-embedding-8b"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# =========================
# 配置
# =========================

QUERY_DIR = "mlebench-nodiv"
KEY_ROOT = "raw-nodiv"
OUTPUT_ROOT = "retrieved/WORK-max"
LITE_ROOT = "retrieved/WORK"

TOPK_TASK = 7
PER_TASK_NOTEBOOK = 4
TOPK_NOTEBOOK = 20

RERANK = False


# =========================
# 工具函数
# =========================

def read_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def normalize(text):
    return text.replace("\n", " ").strip()

def clean(text, max_len=2000):
    text = text.encode("utf-8", "ignore").decode("utf-8")
    return text[:max_len]

def get_embedding(texts, batch_size=16):
    all_embeds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        resp = client.embeddings.create(
            model=EMBED_MODEL,
            input=batch
        )
        all_embeds.extend([d.embedding for d in resp.data])
    return np.array(all_embeds)


# =========================
# Step 1: 构建 key index
# =========================

print("🔹 Building key description index...")

task_names = []
task_texts = []

for task_dir in os.listdir(KEY_ROOT):
    summed_path = os.path.join(KEY_ROOT, task_dir, "summed.txt")
    if not os.path.exists(summed_path):
        continue

    task_names.append(task_dir)
    task_texts.append(clean(normalize(read_file(summed_path))))

task_embeddings = get_embedding(task_texts)
task_embeddings = task_embeddings / np.linalg.norm(task_embeddings, axis=1, keepdims=True)

print(f"✅ Loaded {len(task_names)} tasks")


# =========================
# Reranker
# =========================

class SimpleReranker:
    def rerank(self, query, docs):
        doc_texts = [clean(d["text"]) for d in docs]

        doc_embeds = get_embedding(doc_texts)
        doc_embeds = doc_embeds / np.linalg.norm(doc_embeds, axis=1, keepdims=True)

        q_embed = get_embedding([clean(query)])
        q_embed = q_embed / np.linalg.norm(q_embed, axis=1, keepdims=True)

        scores = cosine_similarity(q_embed, doc_embeds)[0]

        for d, s in zip(docs, scores):
            d["score"] = float(s)

        return sorted(docs, key=lambda x: x["score"], reverse=True)


reranker = SimpleReranker()


# =========================
# 主流程
# =========================

os.makedirs(OUTPUT_ROOT, exist_ok=True)
os.makedirs(LITE_ROOT, exist_ok=True)

query_files = [f for f in os.listdir(QUERY_DIR) if f.endswith(".txt")]

for qf in tqdm(query_files, desc="Processing queries"):
    query_path = os.path.join(QUERY_DIR, qf)
    query_text = clean(normalize(read_file(query_path)))

    # ---------- Step 1: query embedding ----------
    q_embed = get_embedding([query_text])
    q_embed = q_embed / np.linalg.norm(q_embed, axis=1, keepdims=True)

    # ---------- Step 2: task 检索 ----------
    scores = cosine_similarity(q_embed, task_embeddings)[0]
    top_idx = np.argsort(scores)[::-1][:TOPK_TASK]

    top_tasks = [(task_names[i], scores[i]) for i in top_idx]

    # ---------- Step 3: 收集 notebook ----------
    all_docs = []

    for task_name, score in top_tasks:
        task_dir = os.path.join(KEY_ROOT, task_name)

        md_files = sorted(
            [f for f in os.listdir(task_dir) if f.endswith(".md")],
            reverse=True, key=lambda x: int(x.split(":")[1].split("__")[0])
        )[:PER_TASK_NOTEBOOK]

        for fname in md_files:
            fpath = os.path.join(task_dir, fname)

            try:
                text = normalize(read_file(fpath))
            except:
                continue

            all_docs.append({
                "task": task_name,
                "path": fpath,
                "text": text,
                "score": 0.0
            })

    # ---------- Step 4: 选择 notebook ----------
    if len(all_docs) == 0:
        selected_docs = []
    elif RERANK:
        reranked = reranker.rerank(query_text, all_docs)
        selected_docs = reranked[:TOPK_NOTEBOOK]
    else:
        np.random.shuffle(all_docs)  # 防止 task 偏置
        selected_docs = all_docs[:TOPK_NOTEBOOK]

    # ---------- Step 5: 复制（按 notebook 粒度） ----------
    query_name = qf.replace(".txt", "").replace("summed_", "")
    out_base = os.path.join(OUTPUT_ROOT, query_name)
    os.makedirs(out_base, exist_ok=True)

    if query_name in lite:
        lite_base = os.path.join(LITE_ROOT, query_name)
        os.makedirs(lite_base, exist_ok=True)

    task_to_docs = {}
    for d in selected_docs:
        task_to_docs.setdefault(d["task"], []).append(d)

    for task_name, docs in task_to_docs.items():
        src_dir = os.path.join(KEY_ROOT, task_name)
        dst_dir = os.path.join(out_base, task_name)
        os.makedirs(dst_dir, exist_ok=True)

        # 复制 notebook
        for d in docs:
            fname = os.path.basename(d["path"])
            shutil.copy2(d["path"], os.path.join(dst_dir, fname))

        # 确保 summed.txt
        summed_src = os.path.join(src_dir, "summed.txt")
        summed_dst = os.path.join(dst_dir, "summed.txt")

        if os.path.exists(summed_src):
            shutil.copy2(summed_src, summed_dst)

        # lite 同步
        if query_name in lite:
            lite_task_dir = os.path.join(lite_base, task_name)
            os.makedirs(lite_task_dir, exist_ok=True)

            for d in docs:
                fname = os.path.basename(d["path"])
                shutil.copy2(d["path"], os.path.join(lite_task_dir, fname))

            if os.path.exists(summed_src):
                shutil.copy2(summed_src, os.path.join(lite_task_dir, "summed.txt"))

print("🎉 Done!")