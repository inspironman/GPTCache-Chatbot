import os
import json
import time
import csv
from tqdm import tqdm
from gptcache import cache, Config
from gptcache.manager import get_data_manager, CacheBase, VectorBase
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# === Setup Paths ===
SQLITE_PATH = os.path.abspath("sqlite.db")
FAISS_PATH = os.path.abspath("faiss.index")

# Clean up old
for f in [SQLITE_PATH, FAISS_PATH]:
    if os.path.exists(f):
        os.remove(f)

# === Load ALBERT ===
embedding_model = SentenceTransformer("paraphrase-albert-small-v2")

def embed(texts):
    vecs = embedding_model.encode(texts)
    vecs = normalize(vecs)
    return vecs

# === Init GPTCache ===
cache.init(
    embedding_func=embed,
    data_manager=get_data_manager(
        CacheBase("sqlite", db_path=SQLITE_PATH),
        VectorBase("faiss", dimension=768, index_path=FAISS_PATH)
    ),
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.5)  # Tune as needed
)

# === Load Dataset ===
with open("similiar_qqp.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

assert len(dataset) >= 1000, "Need at least 1000!"

# === Index ALL 1000 'origin' ===
print("🔍 Indexing all 1000 'origin' questions...")
for idx, item in enumerate(tqdm(dataset)):
    origin = item.get("origin", "")
    if not isinstance(origin, str) or not origin.strip():
        continue
    emb = embed([origin]).reshape(1, -1)
    cache.data_manager.save(origin, f"ID_{idx}", emb[0])

# === Evaluation ===
results = []
TP = FP = FN = 0
total_time = 0
true_labels = []
pred_labels = []

print("✅ Evaluating all 1000 'similar' questions...")
for idx, item in enumerate(tqdm(dataset)):
    expected = f"ID_{idx}"
    query = item["similar"]

    start = time.time()
    emb = embed([query]).reshape(1, -1)
    search_results = cache.data_manager.search(emb)

    result = "None"
    distance = 1.0

    if search_results and len(search_results[0]) >= 2:
        distance, raw_id = search_results[0]
        if distance <= 0.5:  # threshold
            cache_data = cache.data_manager.s.get_data_by_id(int(raw_id))
            if cache_data and cache_data.answers:
                result = cache_data.answers[0].answer

    duration = time.time() - start
    total_time += duration

    if result == expected:
        result_type = "True Positive"
        TP += 1
        is_match = 1
    elif result == "None":
        result_type = "False Negative"
        FN += 1
        is_match = 0
    else:
        result_type = "False Positive"
        FP += 1
        is_match = 0

    true_labels.append(1)  # every test should match
    pred_labels.append(is_match)

    results.append([query, expected, result, result_type, f"{distance:.4f}", f"{duration:.4f}"])

# === Metrics ===
# Metrics
accuracy = accuracy_score(true_labels, pred_labels)
precision = TP / (TP + FP) if (TP + FP) > 0 else 0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0
f1 = f1_score(true_labels, pred_labels)
avg_time = total_time / len(dataset)

print("\n📊 Final Report")
print(f"✅ Accuracy  : {accuracy*100:.2f}%")
print(f"🎯 Precision : {precision*100:.2f}%")
print(f"📌 Recall    : {recall*100:.2f}%")
print(f"⚖️ F1 Score  : {f1*100:.2f}%")
print(f"⏱ Avg time  : {avg_time:.4f}s")
print(f"TP={TP}, FP={FP}, FN={FN}")

# === Save ===
with open("albert_evaluation_full.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Query", "Expected_ID", "Returned", "Result_Type", "L2_Distance", "Time(s)"])
    writer.writerows(results)

print("\n✅ Saved: albert_evaluation_full.csv")
