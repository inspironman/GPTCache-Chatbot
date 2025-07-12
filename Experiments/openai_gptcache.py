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


# Setup

openai_api_key = os.getenv("OPENAI_API_KEY")
assert openai_api_key, "OPENAI_API_KEY not set!"

SQLITE_PATH = os.path.abspath("sqlite.db")
FAISS_PATH = os.path.abspath("faiss.index")

# Clean up old files if exist
for f in [SQLITE_PATH, FAISS_PATH]:
    if os.path.exists(f):
        os.remove(f)

# Use OpenAI embedding model
embedding_model = GPTCacheOpenAI(
    api_key=openai_api_key,
    model="text-embedding-3-small"
)

cache.init(
    embedding_func=embedding_model.to_embeddings,
    data_manager=get_data_manager(
        CacheBase("sqlite", db_path=SQLITE_PATH),
        VectorBase("faiss", dimension=1536, index_path=FAISS_PATH)
    ),
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.75),  
)


# Load Data


with open("similiar_qqp.json", "r", encoding="utf-8") as f:
    full_dataset = json.load(f)

assert len(full_dataset) >= 1000

index_dataset = full_dataset[:300]    
test_dataset = full_dataset[:1000]   


# Index similar questions ONLY


print("\n Indexing 300 similar questions...")
for idx, item in enumerate(tqdm(index_dataset)):
    similar = item.get("similar", "")
    if not isinstance(similar, str) or not similar.strip():
        continue

    raw_emb = embedding_model.to_embeddings([similar])
    emb = np.array(raw_emb)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)

    cache.data_manager.import_data(
        questions=[similar],
        answers=[f"ID_{idx}"],
        embedding_datas=emb,
        session_ids=[f"session_{idx}"]
    )


# Evaluation loop with corrected logic


results = []
TP = FP = FN = TN = 0
total_time = 0

print("\n Evaluating 1000 origin questions...")

for idx, item in enumerate(tqdm(test_dataset)):
    origin = item["origin"]
    expected_id = "None"
    should_match = False

    # Check if the origin exists in the indexed portion
    for sim_idx, sim_item in enumerate(index_dataset):
        if origin in [sim_item["origin"], sim_item["similar"]]:
            expected_id = f"ID_{sim_idx}"
            should_match = True
            break

    start = time.time()
    vector_base = cache.data_manager.v

    query_emb = embedding_model.to_embeddings([origin])
    emb = np.array(query_emb)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)

    search_result = vector_base.search(emb, top_k=3)

    result = "None"
    score = 1.0

    if search_result and len(search_result[0]) >= 2:
        score = float(search_result[0][0])
        top_raw_id = int(search_result[0][1])

        if score <= 0.75:
            try:
                cache_data = cache.data_manager.s.get_data_by_id(top_raw_id)
                if cache_data and cache_data.answers:
                    result = cache_data.answers[0].answer
            except Exception as e:
                print(f"Exception fetching scalar data by id {top_raw_id}: {e}")

    duration = time.time() - start
    total_time += duration

    #  Apply strict TP/FP/FN/TN logic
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

    # print(f" Query #{idx+1}: {origin[:80]}{'...' if len(origin) > 80 else ''}")
    # print(f"   Expected: {expected_id} | Returned: {result} | Type: {result_type} | Distance: {score:.4f}")

    results.append([
        idx+1,
        origin[:100] + "..." if len(origin) > 100 else origin,
        expected_id,
        result,
        result_type,
        f"{score:.4f}",
        f"{duration:.4f}"
    ])


# Metrics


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


# Save CSV

with open("openai_evaluation.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Test #", "Origin Question", "Expected ID", "Returned ID",
        "Result Type", "Distance", "Time(s)"
    ])
    writer.writerows(results)

print("\n Saved: openai_evaluation.csv")
