# [RecallFlow — Semantic LLM Cache & Streaming Assistant](https://recallflow-0dth.onrender.com/)
[Try RecallFlow live!](https://recallflow-0dth.onrender.com/) It will take sometime to start the Live Demo.

[![CI](https://github.com/inspironman/GPTCache-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/inspironman/GPTCache-Chatbot/actions/workflows/ci.yml)

> **Research Origin:** Developed during the **GRIPS Research Programme at Zhejiang University**, investigating low-latency semantic caching architectures for Large Language Models using **GPTCache**.

**RecallFlow** is a semantic caching research & production dialogue system built on **GPTCache**, **FastAPI**, **FAISS**, **SQLite**, and **SentenceTransformers**. It serves paraphrased LLM queries from local vector memory in milliseconds and streams fresh responses from **Groq** (`openai/gpt-oss-20b`) only on cache misses.

---

## Why RecallFlow?

Calling an LLM API for every user query—even when users ask the same question in slightly different words—adds unnecessary latency and cost. RecallFlow solves this by:
1. Encoding incoming queries locally with **`paraphrase-albert-small-v2`** (zero embedding API cost).
2. Searching a **FAISS** vector index with **hybrid scoring** (`0.80 × cosine_similarity + 0.20 × fuzzy_token_overlap`) to handle casual phrasing and minor typos.
3. Returning cached answers from **SQLite** in milliseconds, or streaming a fresh **Groq** reply via **Server-Sent Events (SSE)** and caching it for future queries.

---

## System Architecture

```mermaid
flowchart LR
    U["User Browser (SSE / Fetch)"] --> API["FastAPI App (main.py)"]
    API --> NORM["Query Normalizer\n(lowercase + punctuation strip)"]
    NORM --> EMB["Local ALBERT Encoder\n(paraphrase-albert-small-v2, 768-d)"]
    EMB --> FAISS["FAISS Top-K Search\n(L2 on Unit Vectors)"]
    FAISS --> HYB["Hybrid Scorer\n(80% Cosine + 20% Fuzzy Token)"]
    HYB -->|"score >= threshold"| HIT["Cache HIT\n(SQLite Answer, ~60ms)"]
    HYB -->|"score < threshold"| MISS["Cache MISS\n(Groq SSE Stream)"]
    MISS --> SAVE["Persist Q&A + Vector\n(SQLite + FAISS LRU)"]
    HIT --> RESP["Response + Live Telemetry"]
    SAVE --> RESP
```

### Request Flow (Hit vs. Miss)

```mermaid
sequenceDiagram
    participant U as User
    participant C as RecallFlow Cache
    participant G as Groq LLM

    U->>C: Ask question
    alt Cache HIT (similar question found)
        C-->>U: Instant cached reply (~60 ms)
    else Cache MISS (new question)
        C->>G: Stream completion
        G-->>U: Streamed reply
        C->>C: Save Q&A + vector for next time
    end
```

---

## Benchmark Results (1,000 Quora Question Pairs)

Evaluated in [`Experiments/`](Experiments/) across 1,000 QQP pairs comparing local ALBERT embeddings against OpenAI's hosted embedding APIs:

| Experiment | Samples | Accuracy | Precision | Recall | Avg Latency |
|---|---:|---:|---:|---:|---:|
| **Local ALBERT** (`300/1000` QQP) | 1,000 | **88.6%** | 72.3% | **97.9%** | **60.4 ms** |
| **OpenAI `text-embedding-3-large`** (`300/1000` QQP) | 1,000 | 86.4% | 83.2% | 68.1% | 538.2 ms |
| **Local ALBERT** (`1000/1000` QQP) | 1,000 | 80.0% | **88.7%** | 89.1% | 471.5 ms |
| **OpenAI `ada-002` + GPTCache** (`1000/1000` QQP) | 1,000 | 85.4% | 85.4% | 100.0% | 535.7 ms |

```mermaid
xychart-beta
    title "Average Query Latency (ms) — Lower is Better"
    x-axis ["Local ALBERT (300)", "Local ALBERT (1000)", "OpenAI ada-002", "OpenAI 3-large"]
    y-axis "Latency (ms)" 0 --> 600
    bar [60.4, 471.5, 535.7, 538.2]
```

> **Takeaway:** Local ALBERT achieved **8.9× lower latency** (`60.4 ms` vs `538.2 ms`) and higher overall accuracy (`88.6%` vs `86.4%`) with **\$0 embedding cost**.

---

## Key Features & Security

- **Hybrid Semantic + Fuzzy Matching:** Handles casing, punctuation, and minor typos without lowering the threshold for unrelated queries.
- **Live Sensitivity Control:** Switch between **Strict (85%)**, **Balanced (72%)**, and **Flexible (60%)** directly in the UI.
- **Memory Inspector & Demo Mode:** View cached Q&A pairs, delete individual entries, or load 4 sample topics with one click.
- **Security & Maintainability:**
  - `.env`-backed secrets (`GROQ_API_KEY`, `SESSION_SECRET_KEY` with runtime CSPRNG fallback).
  - Server-side session history (avoids 4 KB cookie overflow).
  - Security headers middleware (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`) and XSS-safe Markdown rendering.
  - Graceful `lifespan` shutdown flushing FAISS to disk + LRU eviction (`CACHE_MAX_SIZE`).

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web chat interface |
| `POST` | `/api/chat` | Synchronous chat (JSON response) |
| `POST` | `/api/chat/stream` | Streaming chat via Server-Sent Events |
| `GET` | `/api/stats` | Live hit rate, latency, and entry count |
| `POST` | `/api/threshold` | Update similarity threshold (`0.30`–`0.98`) |
| `GET` | `/api/cache` | List active cached Q&A entries |
| `POST` | `/api/cache/seed` | Load 4 sample everyday topics into cache |
| `DELETE` | `/api/cache/{entry_id}` | Delete a specific cached entry |
| `GET` | `/api/benchmarks` | Load experiment metrics from `Experiments/` |
| `POST` | `/api/clear` | Clear current chat session history |
| `GET` | `/health` | Health check & active model info |

---

## Project Structure

```text
GPTCache-Chatbot/
├── my_dialogue_app/
│   ├── main.py              # FastAPI app, routes, SSE streaming, security middleware
│   ├── cache_service.py     # SemanticCacheService (ALBERT + FAISS + SQLite + hybrid scoring)
│   ├── llm_client.py        # GroqClient (sync & streaming Chat Completions via httpx)
│   ├── benchmarks.py        # Dynamic CSV metric aggregator for Experiments/
│   ├── config.py            # Environment & path configuration
│   ├── templates/index.html # Responsive chat UI, Memory & Benchmarks modals
│   └── static/style.css     # Clean light-theme styling
├── Experiments/             # QQP evaluation scripts & benchmark CSVs
├── tests/
│   └── test_app.py          # Automated pytest suite (TestClient + mocked LLM/embeddings)
├── .env.example             # Environment variable template
└── requirements.txt         # Direct Python dependencies
```

---

## Quickstart

1. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Set `GROQ_API_KEY` (free credits available at [console.groq.com](https://console.groq.com)).

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the server:**
   ```bash
   python -m uvicorn my_dialogue_app.main:app --reload
   ```
   Open **http://127.0.0.1:8000** in your browser.

4. **Run the test suite:**
   ```bash
   python -m pytest tests/test_app.py -v
   ```
   All 6 tests verify `/health`, `/` rendering, cache hit/miss behavior, SSE streaming, live threshold updates, cache seeding/listing/deletion, and missing-key error handling.

---

## Docker & Deployment

Run locally with Docker:
```bash
docker build -t recallflow .
docker run -p 7860:7860 --env-file .env recallflow
```
Open **http://127.0.0.1:7860** in your browser.

> **Hugging Face Spaces:** Create a new Space with the **Docker** SDK, push this repository, and add `GROQ_API_KEY` under **Settings → Variables and secrets**. The container listens on port `7860` by default.
