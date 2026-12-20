from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from my_dialogue_app.cache_service import SemanticCacheService
from my_dialogue_app.llm_client import GroqClient, GroqClientError
from my_dialogue_app.main import create_app


def _deterministic_embed(texts: list[str]) -> np.ndarray:
    """Tiny 4-D embedding function that maps paraphrases close together."""
    vectors = []
    for text in texts:
        t = text.lower()
        if "semantic" in t and "cach" in t:
            vec = np.array([0.95, 0.25, 0.1, 0.05], dtype=np.float32)
        elif "faiss" in t:
            vec = np.array([0.1, 0.95, 0.2, 0.1], dtype=np.float32)
        else:
            vec = np.array([0.1, 0.1, 0.95, 0.2], dtype=np.float32)
        vec /= np.linalg.norm(vec)
        vectors.append(vec)
    return np.vstack(vectors)


class FakeGroqClient(GroqClient):
    def __init__(self, fail: bool = False):
        super().__init__(api_key="test-key")
        self.calls = 0
        self.fail = fail

    def chat(self, messages, temperature: float = 0.7) -> str:
        self.calls += 1
        if self.fail:
            raise GroqClientError("GROQ_API_KEY is not set.")
        return f"Groq reply #{self.calls}: {messages[-1]['content']}"

    def chat_stream(self, messages, temperature: float = 0.7):
        reply = self.chat(messages, temperature=temperature)
        for word in reply.split(" "):
            yield word + " "


def _build_client(tmp_path: Path, fail_llm: bool = False):
    cache_svc = SemanticCacheService(
        sqlite_path=str(tmp_path / "test_cache.db"),
        faiss_path=str(tmp_path / "test_faiss.index"),
        similarity_threshold=0.90,
        embed_fn=_deterministic_embed,
        embedding_dim=4,
    )
    llm = FakeGroqClient(fail=fail_llm)
    app = create_app(cache_service=cache_svc, llm_client=llm)
    return TestClient(app), llm


def test_health_and_home(tmp_path):
    client, _ = _build_client(tmp_path)
    with client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        home = client.get("/")
        assert home.status_code == 200
        assert "Smart Chat Assistant" in home.text


def test_semantic_cache_hit_and_miss(tmp_path):
    client, llm = _build_client(tmp_path)
    with client:
        # First query -> MISS (calls Groq)
        r1 = client.post("/api/chat", json={"message": "What is semantic caching?"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["cached"] is False
        assert llm.calls == 1

        # Paraphrased query -> HIT (skips Groq)
        r2 = client.post(
            "/api/chat", json={"message": "Explain how semantic caching works"}
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["cached"] is True
        assert d2["similarity"] >= 0.90
        assert d2["answer"] == d1["answer"]
        assert llm.calls == 1

        # Different topic -> MISS (calls Groq)
        r3 = client.post("/api/chat", json={"message": "Why use FAISS?"})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["cached"] is False
        assert llm.calls == 2

        stats = client.get("/api/stats").json()
        assert stats["total_queries"] == 3
        assert stats["cache_hits"] == 1
        assert stats["cache_misses"] == 2
        assert stats["cached_entries"] == 2
        assert stats["hit_rate"] == 33.3


def test_clear_session_preserves_cache(tmp_path):
    client, llm = _build_client(tmp_path)
    with client:
        client.post("/api/chat", json={"message": "What is semantic caching?"})
        clear_res = client.post("/api/clear")
        assert clear_res.status_code == 200
        assert clear_res.json()["cleared"] is True

        # Cache still hits even after UI session history is cleared
        r2 = client.post("/api/chat", json={"message": "What is semantic caching?"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True
        assert llm.calls == 1


def test_missing_groq_key_returns_502(tmp_path):
    client, _ = _build_client(tmp_path, fail_llm=True)
    with client:
        res = client.post("/api/chat", json={"message": "Hello"})
        assert res.status_code == 502
        assert "GROQ_API_KEY" in res.json()["detail"]


def test_update_threshold_endpoint(tmp_path):
    client, _ = _build_client(tmp_path)
    with client:
        res = client.post("/api/threshold", json={"threshold": 0.72})
        assert res.status_code == 200
        assert res.json()["similarity_threshold"] == 0.72
        assert client.get("/api/stats").json()["similarity_threshold"] == 0.72


def test_stream_cache_seed_list_delete_and_benchmarks(tmp_path):
    client, llm = _build_client(tmp_path)
    with client:
        # Seed sample topics
        seed_res = client.post("/api/cache/seed")
        assert seed_res.status_code == 200
        assert seed_res.json()["added"] >= 1

        # List cached entries and delete one
        list_res = client.get("/api/cache").json()
        assert len(list_res["entries"]) >= 1
        first_id = list_res["entries"][0]["id"]
        del_res = client.delete(f"/api/cache/{first_id}")
        assert del_res.status_code == 200

        # Stream a miss, then stream a hit
        s1 = client.post("/api/chat/stream", json={"message": "Why use FAISS?"})
        assert s1.status_code == 200
        assert "event: done" in s1.text
        assert llm.calls == 1

        s2 = client.post("/api/chat/stream", json={"message": "Why use FAISS?"})
        assert s2.status_code == 200
        assert '"cached": true' in s2.text
        assert llm.calls == 1

        # Benchmarks endpoint
        bench = client.get("/api/benchmarks")
        assert bench.status_code == 200
        assert "benchmarks" in bench.json()
