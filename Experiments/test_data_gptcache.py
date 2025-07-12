import os
import json
import time
import csv
from tqdm import tqdm
from gptcache import cache, Config
from gptcache.adapter import openai as gptcache_openai
from gptcache.embedding import OpenAI
from gptcache.manager import get_data_manager, CacheBase, VectorBase
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# ---- Load and Configure GPTCache ----
openai_api_key = os.getenv("OPENAI_API_KEY")
assert openai_api_key, "Set your OPENAI_API_KEY env var!"

SQLITE_PATH = os.path.abspath("sqlite.db")
FAISS_PATH = os.path.abspath("faiss.index")

for f in [SQLITE_PATH, FAISS_PATH]:
    if os.path.exists(f):
        os.remove(f)

embedding_model = OpenAI(api_key=openai_api_key)
cache.init(
    embedding_func=embedding_model.to_embeddings,
    data_manager = get_data_manager(
        CacheBase("sqlite", db_path=SQLITE_PATH),
        VectorBase("faiss", dimension=1536, index_path=FAISS_PATH)
    ),
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.7),
)

# ---- Load Dataset ----
with open("similiar_qqp.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# ---- Index ALL 1000 'origin' ----
print("📦 Indexing all 1000 'origin' questions...")
for idx, item in enumerate(dataset):
    origin = item.get("origin", "")
    if not isinstance(origin, str) or not origin.strip():
        continue
    cache.import_data([origin], [f"ID_{idx}"])

# ---- Evaluation ----
results = []
true_labels = []  # 1 = should match
pred_labels = []  # 1 = matched correctly, 0 = did not match or wrong
total_time = 0
tp = fp = fn = 0

print("🔍 Evaluating on 'similar' questions...")
for idx, item in enumerate(tqdm(dataset)):
    expected = f"ID_{idx}"
    query = item["similar"]

    start = time.time()
    try:
        response = gptcache_openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Return only the cached ID for this query."},
                {"role": "user", "content": query}
            ]
        )
        duration = time.time() - start
        total_time += duration

        result = gptcache_openai.get_message_from_openai_answer(response).strip()

        if result == expected:
            result_type = "True Positive"
            tp += 1
            is_match = 1
        elif result.lower() in ["none", ""]:
            result_type = "False Negative"
            fn += 1
            is_match = 0
        else:
            result_type = "False Positive"
            fp += 1
            is_match = 0

        pred_labels.append(is_match)
        true_labels.append(1)  # every test should match

        results.append([query, expected, result, result_type, f"{duration:.2f}"])

    except Exception as e:
        print(f"⚠️ Error at {idx}: {e}")
        fn += 1
        pred_labels.append(0)
        true_labels.append(1)
        results.append([query, expected, "Error", "False Negative", "N/A"])

# ---- Metrics ----
accuracy = accuracy_score(true_labels, pred_labels)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = f1_score(true_labels, pred_labels)
avg_time = total_time / len(dataset)

print("\n📊 Final Report")
print(f"✅ Accuracy  : {accuracy*100:.2f}%")
print(f"🎯 Precision : {precision*100:.2f}%")
print(f"📌 Recall    : {recall*100:.2f}%")
print(f"⚖️ F1 Score  : {f1*100:.2f}%")
print(f"⏱ Avg time  : {avg_time:.2f}s")
print(f"TP={tp}, FP={fp}, FN={fn}")

# ---- Save ----
with open("new_evaluation_report.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Query", "Expected_ID", "Returned", "Result_Type", "Time(s)"])
    writer.writerows(results)
