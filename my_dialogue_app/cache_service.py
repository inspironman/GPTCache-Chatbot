from dataclasses import dataclass
from difflib import SequenceMatcher
import os
import re
import threading
from typing import Callable, List, Optional
import numpy as np
from gptcache.manager import CacheBase, VectorBase, get_data_manager

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "to", "for", "of", "in",
    "on", "at", "by", "with", "how", "what", "why", "when", "where", "who",
    "do", "does", "did", "can", "could", "i", "me", "my", "you", "your",
    "please", "tell", "give", "make", "write",
}

DEMO_QA_PAIRS = [
    (
        "How do I make crispy roasted potatoes?",
        "### Crispy Roasted Potatoes\n"
        "1. **Preheat** oven to 425°F (220°C).\n"
        "2. **Prep:** Cut 2 lb Yukon Gold potatoes into ½-inch cubes, rinse, and pat completely dry.\n"
        "3. **Season:** Toss with 2 Tbsp olive oil, 1 tsp salt, ½ tsp black pepper, and ½ tsp garlic powder.\n"
        "4. **Roast:** Spread in a single layer and roast 25–30 min, flipping halfway, until golden and crisp.",
    ),
    (
        "Plan a relaxing 3-day weekend trip in Rome",
        "### 3-Day Relaxing Rome Itinerary\n"
        "- **Day 1:** Morning stroll through Piazza Navona & the Pantheon, leisurely lunch in Trastevere, sunset at Gianicolo Hill.\n"
        "- **Day 2:** Early Colosseum & Roman Forum visit, afternoon gelato & espresso break near Campo de' Fiori.\n"
        "- **Day 3:** Borghese Gardens walk, Spanish Steps, and a slow farewell dinner in Monti.",
    ),
    (
        "Write a polite email to reschedule a meeting",
        "Subject: Request to Reschedule Our Meeting\n\n"
        "Hi [Name],\n\n"
        "I hope you're doing well. Something unexpected came up on my schedule, and I was hoping we could move our upcoming meeting to another time that works for you—perhaps [Day] at [Time]?\n\n"
        "Apologies for any inconvenience, and thank you for your flexibility!\n\n"
        "Best regards,\n[Your Name]",
    ),
    (
        "What are 5 simple tips for sleeping better at night?",
        "### 5 Simple Sleep Tips\n"
        "1. **Keep a consistent schedule** — wake up and go to bed at the same time daily.\n"
        "2. **Dim screens 45 minutes before bed** to reduce blue light.\n"
        "3. **Keep your room cool and dark** (around 65°F / 18°C).\n"
        "4. **Avoid caffeine after 2 PM** and heavy meals right before sleep.\n"
        "5. **Wind down** with light reading or deep breathing.",
    ),
]


def _normalize_query(text: str) -> str:
    """Normalize casing, whitespace, and trailing punctuation for better cache recall."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return cleaned.rstrip("?!.,;:")


def _fuzzy_token_score(query: str, candidate: str) -> float:
    """Compute fuzzy token overlap (handles minor typos like 'reciepe' vs 'recipe')."""
    q_tokens = [
        t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOPWORDS
    ]
    c_tokens = [
        t for t in re.findall(r"[a-z0-9]+", candidate.lower()) if t not in _STOPWORDS
    ]
    if not q_tokens or not c_tokens:
        return 0.0

    total = 0.0
    for qt in q_tokens:
        best = max(SequenceMatcher(None, qt, ct).ratio() for ct in c_tokens)
        if best >= 0.72:
            total += best
    return total / len(q_tokens)


@dataclass
class CacheLookupResult:
    hit: bool
    answer: Optional[str]
    matched_question: Optional[str]
    similarity: float
    embedding: np.ndarray


class SemanticCacheService:
    """Manages local embeddings, FAISS vector search, SQLite storage, and telemetry."""

    def __init__(
        self,
        sqlite_path: str,
        faiss_path: str,
        similarity_threshold: float = 0.72,
        max_size: int = 5000,
        embed_fn: Optional[Callable[[list[str]], np.ndarray]] = None,
        embedding_dim: Optional[int] = None,
        model_name: str = "paraphrase-albert-small-v2",
    ):
        self.similarity_threshold = similarity_threshold
        self._lock = threading.Lock()

        if embed_fn is not None:
            self._embed_fn = embed_fn
            self.dimension = embedding_dim or int(self._embed_fn(["dim check"]).shape[-1])
        elif os.getenv("EMBEDDING_BACKEND", "").lower() == "fastembed":
            from fastembed import TextEmbedding

            fe_model_name = (
                model_name
                if model_name != "paraphrase-albert-small-v2"
                else "BAAI/bge-small-en-v1.5"
            )
            model = TextEmbedding(model_name=fe_model_name)
            self.dimension = len(next(model.embed(["dim check"])))

            def _encode(texts: list[str]) -> np.ndarray:
                vecs = list(model.embed(texts))
                return np.asarray(vecs, dtype=np.float32)

            self._embed_fn = _encode
        else:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(model_name, local_files_only=True)
            except Exception:
                model = SentenceTransformer(model_name)
            self.dimension = model.get_sentence_embedding_dimension()

            def _encode(texts: list[str]) -> np.ndarray:
                vecs = model.encode(texts, normalize_embeddings=True)
                return np.asarray(vecs, dtype=np.float32)

            self._embed_fn = _encode

        self.data_manager = get_data_manager(
            CacheBase("sqlite", db_path=sqlite_path),
            VectorBase("faiss", dimension=self.dimension, index_path=faiss_path),
            max_size=max_size,
            eviction="LRU",
        )

        # Runtime telemetry
        self.total_queries = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self._total_latency_ms = 0.0

    def embed(self, text: str) -> np.ndarray:
        """Compute a unit-normalized float32 embedding for a normalized string."""
        normalized_text = _normalize_query(text) or text.strip()
        vec = self._embed_fn([normalized_text])
        arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        norm = np.linalg.norm(arr, axis=1, keepdims=True)
        norm = np.where(norm == 0, 1.0, norm)
        return (arr / norm).astype(np.float32)

    def set_threshold(self, threshold: float) -> float:
        with self._lock:
            self.similarity_threshold = max(0.3, min(0.98, float(threshold)))
            return self.similarity_threshold

    def lookup(self, query: str) -> CacheLookupResult:
        """Search top-k candidates and rank with hybrid cosine + fuzzy token score."""
        emb = self.embed(query)
        with self._lock:
            hits = self.data_manager.search(emb, top_k=3)
            if not hits:
                return CacheLookupResult(
                    hit=False,
                    answer=None,
                    matched_question=None,
                    similarity=0.0,
                    embedding=emb[0],
                )

            best_score = -1.0
            best_answer = None
            best_question = None

            for hit in hits:
                distance, raw_id = hit
                if int(raw_id) < 0:
                    continue
                scalar_data = self.data_manager.get_scalar_data(hit)
                if not scalar_data or not scalar_data.answers:
                    continue

                cosine_sim = float(max(0.0, min(1.0, 1.0 - (float(distance) / 2.0))))
                if cosine_sim >= 0.45:
                    fuzzy = _fuzzy_token_score(query, scalar_data.question)
                    score = min(1.0, 0.80 * cosine_sim + 0.20 * fuzzy)
                else:
                    score = cosine_sim

                if score > best_score:
                    best_score = score
                    best_answer = scalar_data.answers[0].answer
                    best_question = scalar_data.question

        if best_score < 0:
            return CacheLookupResult(
                hit=False,
                answer=None,
                matched_question=None,
                similarity=0.0,
                embedding=emb[0],
            )

        is_hit = best_score >= self.similarity_threshold and best_answer is not None
        return CacheLookupResult(
            hit=is_hit,
            answer=best_answer if is_hit else None,
            matched_question=best_question,
            similarity=best_score,
            embedding=emb[0],
        )

    def save(self, question: str, answer: str, embedding: np.ndarray) -> None:
        """Store a new question-answer pair and its embedding in the cache."""
        with self._lock:
            self.data_manager.save(question, answer, embedding)

    def list_entries(self, limit: int = 50) -> List[dict]:
        """Return recent active cache entries for inspection in the UI."""
        with self._lock:
            ids = self.data_manager.s.get_ids(deleted=False) or []
            entries = []
            for entry_id in reversed(ids[-limit:]):
                data = self.data_manager.s.get_data_by_id(int(entry_id))
                if data and data.answers:
                    entries.append(
                        {
                            "id": int(entry_id),
                            "question": data.question,
                            "answer_preview": data.answers[0].answer[:140],
                        }
                    )
            return entries

    def delete_entry(self, entry_id: int) -> bool:
        """Delete a single entry from SQLite and FAISS."""
        with self._lock:
            self.data_manager.s.mark_deleted([entry_id])
            self.data_manager.v.delete([entry_id])
            return True

    def seed_demo_entries(self) -> int:
        """Pre-populate everyday Q&As if not already cached. Returns count added."""
        added = 0
        for question, answer in DEMO_QA_PAIRS:
            lookup = self.lookup(question)
            if not lookup.hit:
                self.save(question, answer, lookup.embedding)
                added += 1
        return added

    def record_query(self, hit: bool, latency_ms: float) -> None:
        with self._lock:
            self.total_queries += 1
            if hit:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
            self._total_latency_ms += latency_ms

    def get_stats(self) -> dict:
        with self._lock:
            hit_rate = (
                (self.cache_hits / self.total_queries) * 100.0
                if self.total_queries > 0
                else 0.0
            )
            avg_latency = (
                self._total_latency_ms / self.total_queries
                if self.total_queries > 0
                else 0.0
            )
            cached_entries = self.data_manager.v.count()
            return {
                "total_queries": self.total_queries,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
                "hit_rate": round(hit_rate, 1),
                "avg_latency_ms": round(avg_latency, 1),
                "cached_entries": int(cached_entries),
                "similarity_threshold": self.similarity_threshold,
            }

    def flush(self) -> None:
        with self._lock:
            self.data_manager.flush()
