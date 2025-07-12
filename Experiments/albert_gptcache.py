import os
import json
import time
import csv
import numpy as np
from tqdm import tqdm
from gptcache import cache, Config
from gptcache.manager import get_data_manager, CacheBase, VectorBase
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer


# Setup


SQLITE_PATH = os.path.abspath("sqlite.db")
FAISS_PATH = os.path.abspath("faiss.index")

# Clean up old files
for f in [SQLITE_PATH, FAISS_PATH]:
    if os.path.exists(f):
        os.remove(f)

# Load ALBERT model
embedding_model = SentenceTransformer("paraphrase-albert-small-v2")

# Normalized embedding function
def embed(texts):
    vecs = embedding_model.encode(texts)
    vecs = normalize(vecs)
    return vecs

# Initialize cache
cache.init(
    embedding_func=embed,
    data_manager=get_data_manager(
        CacheBase("sqlite", db_path=SQLITE_PATH),
        VectorBase("faiss", dimension=768, index_path=FAISS_PATH)
    ),
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.5)  # you can tune this
)


# Load Data


with open("similiar_qqp.json", "r", encoding="utf-8") as f:
    full_dataset = json.load(f)

assert len(full_dataset) >= 1000, "Need at least 1000 data points!"

index_dataset = full_dataset[:300]
test_dataset = full_dataset[:1000]


# Index similar only (or both, up to you)


print("\nIndexing 300 similar questions...")
for idx, item in enumerate(tqdm(index_dataset)):
    similar = item.get("similar", "")
    if not isinstance(similar, str) or not similar.strip():
        continue
    emb = embed([similar]).reshape(1, -1)
    cache.data_manager.save(similar, f"ID_{idx}", emb[0])


# Evaluation loop


results = []
TP, FP, FN, TN = 0, 0, 0, 0
total_time = 0

print("\n Evaluating 1000 origin questions...")

for idx, item in enumerate(tqdm(test_dataset)):
    origin = item["origin"]

    if idx < len(index_dataset):
        expected_id = f"ID_{idx}"
        should_match = True
    else:
        expected_id = "None"
        should_match = False

    start = time.time()
    emb = embed([origin]).reshape(1, -1)
    search_results = cache.data_manager.search(emb)

    result = "None"
    distance = 1.0

    if search_results and len(search_results[0]) >= 2:
        distance, raw_id = search_results[0]

        if distance <= 0.5:  # TUNING 
            cache_data = cache.data_manager.s.get_data_by_id(int(raw_id))
            if cache_data and cache_data.answers:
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
        idx + 1,
        origin[:100] + "..." if len(origin) > 100 else origin,
        expected_id,
        result,
        result_type,
        f"{distance:.4f}",
        f"{duration:.4f}"
    ])


# Final metrics


precision = TP / (TP + FP) if (TP + FP) else 0
recall = TP / (TP + FN) if (TP + FN) else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) else 0
accuracy = (TP + TN) / len(test_dataset)
avg_time = total_time / len(test_dataset)

print("\n📊 Final Report")
print(f"✅ Accuracy  : {accuracy*100:.2f}%")
print(f"🎯 Precision : {precision*100:.2f}%")
print(f"📌 Recall    : {recall*100:.2f}%")
print(f"⚖️ F1 Score  : {f1*100:.2f}%")
print(f"⏱ Avg. time : {avg_time:.4f}s")
print(f"🔢 TP: {TP} | FP: {FP} | FN: {FN} | TN: {TN}")

with open("albert_evaluation.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Test #", "Question", "Expected ID", "Returned ID",
        "Result Type", "L2 Distance", "Time(s)"
    ])
    writer.writerows(results)

print("\n Saved: albert_evaluation.csv")
