import os
import json
import time
import csv
import numpy as np
from tqdm import tqdm
from gptcache import cache, Config
from gptcache.embedding import OpenAI as GPTCacheOpenAI
from gptcache.manager import get_data_manager, CacheBase, VectorBase
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

def normalize(vecs):
    vecs = np.array(vecs)
    if vecs.ndim == 1:
        vecs = vecs.reshape(1, -1)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms

def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2.T)

openai_api_key = os.getenv("OPENAI_API_KEY")
assert openai_api_key, "OPENAI_API_KEY not set!"

SQLITE_PATH = os.path.abspath("sqlite.db")
FAISS_PATH = os.path.abspath("faiss.index")

for f in [SQLITE_PATH, FAISS_PATH]:
    if os.path.exists(f):
        os.remove(f)

embedding_model = GPTCacheOpenAI(
    api_key=openai_api_key,
    model="text-embedding-3-large"
)

cache.init(
    embedding_func=embedding_model.to_embeddings,
    data_manager=get_data_manager(
        CacheBase("sqlite", db_path=SQLITE_PATH),
        VectorBase("faiss", dimension=3072, index_path=FAISS_PATH)
    ),
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.8),
)

with open("similiar_qqp.json", "r", encoding="utf-8") as f:
    full_dataset = json.load(f)

index_dataset = full_dataset[:300]
test_dataset = full_dataset[:1000]

print("\nIndexing 300 similar questions...")
for idx, item in enumerate(tqdm(index_dataset)):
    similar = item.get("similar", "")
    if not similar.strip():
        continue

    emb = normalize(embedding_model.to_embeddings([similar]))
    cache.data_manager.import_data(
        questions=[similar],
        answers=[f"ID_{idx}"],
        embedding_datas=emb,
        session_ids=[f"session_{idx}"]
    )

results = []
TP = FP = FN = TN = 0
total_time = 0

index_lookup = {}
for sim_idx, sim_item in enumerate(index_dataset):
    index_lookup.setdefault(sim_item["origin"], f"ID_{sim_idx}")
    index_lookup.setdefault(sim_item["similar"], f"ID_{sim_idx}")

print("\nEvaluating 1000 origin questions...")
for idx, item in enumerate(tqdm(test_dataset)):
    origin = item["origin"]
    expected_id = index_lookup.get(origin, "None")
    should_match = expected_id != "None"

    start = time.time()
    emb = normalize(embedding_model.to_embeddings([origin]))
    search_result = cache.data_manager.v.search(emb, top_k=3)

    result = "None"
    score = 0.0

    if search_result and len(search_result[0]) >= 2:
        candidate_id = int(search_result[0][1])
        cache_data = cache.data_manager.s.get_data_by_id(candidate_id)
        
        if cache_data and cache_data.embedding_data is not None:
            db_vec = normalize(cache_data.embedding_data)
            score = cosine_similarity(emb, db_vec)[0][0]
            if score >= 0.8 and cache_data.answers:
                result = cache_data.answers[0].answer

    duration = time.time() - start
    total_time += duration

    if should_match:
        if result == expected_id:
            result_type = "True Positive"
            TP += 1
        elif result == "None":
            result_type = "False Negative"
            FN += 1
        else:
            result_type = "False Positive"
            FP += 1
    else:
        if result == "None":
            result_type = "True Negative"
            TN += 1
        else:
            result_type = "False Positive"
            FP += 1

    results.append([
        idx + 1, origin[:80], expected_id, result, result_type,
        f"{score:.4f}", f"{duration:.4f}"
    ])

precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
accuracy = (TP + TN) / len(test_dataset)
avg_time = total_time / len(test_dataset)

print("\n📊 Final Report")
print(f"✅ Accuracy  : {accuracy*100:.2f}%")
print(f"🎯 Precision : {precision*100:.2f}%")
print(f"📌 Recall    : {recall*100:.2f}%")
print(f"⚖️ F1 Score  : {f1*100:.2f}%")
print(f"⏱ Avg. time : {avg_time:.4f}s")
print(f"🔢 TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")

with open("openai_evaluation.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Test #", "Origin Question", "Expected ID", "Returned ID",
        "Result Type", "Cosine Sim", "Time(s)"
    ])
    writer.writerows(results)

print("\n✅ Results saved to: openai_evaluation.csv")
