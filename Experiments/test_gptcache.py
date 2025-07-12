import os
import time
import csv
import openai  # Version 0.28
from gptcache import cache, Config
from gptcache.adapter import openai as gptcache_openai
from gptcache.embedding import OpenAI
from gptcache.manager import get_data_manager, CacheBase, VectorBase
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation

openai.api_key = os.getenv("OPENAI_API_KEY")
if not openai.api_key:
    raise EnvironmentError("OPENAI_API_KEY not set!")

embedding_model = OpenAI(api_key=openai.api_key)
data_manager = get_data_manager(
    CacheBase("sqlite"),
    VectorBase("faiss", dimension=embedding_model.dimension),
)

cache.init(
    embedding_func=embedding_model.to_embeddings,
    data_manager=data_manager,
    similarity_evaluation=SearchDistanceEvaluation(),
    config=Config(similarity_threshold=0.95),
)

def ask_question(question):
    start = time.time()

    response = gptcache_openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question},
        ]
    )

    duration = time.time() - start
    answer = gptcache_openai.get_message_from_openai_answer(response)
    return answer, duration

def main():
    questions = [
        "What is GitHub?",
        "Explain GPTCache",
        "Define Java",
        "What is stack overflow?",
        "Tell me something about open source software",
        "Who developed Python?",
        "What is machine learning?",
        "Explain neural networks",
        "What is the capital of France?",
        "How to bake a cake?"
    ]

    # Prepare CSV file for logging
    csv_filename = "cache_results.csv"
    with open(csv_filename, mode='w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['question', 'response_time_seconds', 'cache_hit', 'answer']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for q in questions:
            print(f"\n>>> Q: {q}")
            answer, timing = ask_question(q)
            # Heuristic: if response time < 1s assume cache hit else miss (adjust threshold if needed)
            cache_hit = timing < 1.0  
            print(f"⏱️ Time: {timing:.2f}s {'(cache hit)' if cache_hit else '(cache miss)'}")
            print(f"✅ A: {answer[:150]}...\n")  # Show partial answer to avoid long prints

            writer.writerow({
                'question': q,
                'response_time_seconds': timing,
                'cache_hit': cache_hit,
                'answer': answer.replace('\n', ' ').replace('\r', '')
            })

    print(f"Results saved to {csv_filename}")

if __name__ == "__main__":
    main()
