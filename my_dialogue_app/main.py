from contextlib import asynccontextmanager
import json
import secrets
import time
from typing import Dict, List, Optional

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from my_dialogue_app import config
from my_dialogue_app.benchmarks import load_benchmarks
from my_dialogue_app.cache_service import SemanticCacheService
from my_dialogue_app.llm_client import GroqClient, GroqClientError

MAX_HISTORY_PER_SESSION = 50
MAX_CONTEXT_TURNS = 6


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class ThresholdRequest(BaseModel):
    threshold: float = Field(..., ge=0.3, le=0.98)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    cache_service: Optional[SemanticCacheService] = None,
    llm_client: Optional[GroqClient] = None,
) -> FastAPI:
    """Application factory so tests can inject mock cache/LLM dependencies."""
    session_store: Dict[str, List[dict]] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.cache_service is None:
            app.state.cache_service = SemanticCacheService(
                sqlite_path=str(config.SQLITE_PATH),
                faiss_path=str(config.FAISS_PATH),
                similarity_threshold=config.SIMILARITY_THRESHOLD,
                max_size=config.CACHE_MAX_SIZE,
                model_name=config.EMBEDDING_MODEL_NAME,
            )
        if app.state.llm_client is None:
            app.state.llm_client = GroqClient(
                api_key=config.GROQ_API_KEY,
                model=config.GROQ_MODEL,
                base_url=config.GROQ_BASE_URL,
            )
        yield
        app.state.cache_service.flush()

    app = FastAPI(title="RecallFlow — Semantic LLM Cache", lifespan=lifespan)
    app.state.cache_service = cache_service
    app.state.llm_client = llm_client
    app.state.session_store = session_store

    app.mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static")
    templates = Jinja2Templates(directory=str(config.TEMPLATES_DIR))
    app.add_middleware(
        SessionMiddleware,
        secret_key=config.SESSION_SECRET_KEY,
        same_site="lax",
        https_only=False,  # Set True behind TLS in production
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    def _get_session_id(request: Request) -> str:
        sid = request.session.get("sid")
        if not sid:
            sid = secrets.token_urlsafe(16)
            request.session["sid"] = sid
        return sid

    def _get_history(request: Request) -> List[dict]:
        sid = _get_session_id(request)
        return session_store.setdefault(sid, [])

    def _build_messages(history: List[dict], user_message: str) -> List[dict]:
        messages = [
            {"role": "system", "content": "You are a helpful, concise assistant."}
        ]
        for turn in history[-MAX_CONTEXT_TURNS:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({"role": "user", "content": user_message})
        return messages

    def _append_history(history: List[dict], entry: dict) -> None:
        history.append(entry)
        if len(history) > MAX_HISTORY_PER_SESSION:
            del history[:-MAX_HISTORY_PER_SESSION]

    def _process_message(request: Request, user_message: str) -> dict:
        cleaned = user_message.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        cache_svc: SemanticCacheService = request.app.state.cache_service
        llm: GroqClient = request.app.state.llm_client
        history = _get_history(request)

        start = time.perf_counter()
        lookup = cache_svc.lookup(cleaned)

        if lookup.hit and lookup.answer is not None:
            answer = lookup.answer
            is_hit = True
        else:
            messages = _build_messages(history, cleaned)
            try:
                answer = llm.chat(messages)
            except GroqClientError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

            cache_svc.save(cleaned, answer, lookup.embedding)
            is_hit = False

        latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
        cache_svc.record_query(is_hit, latency_ms)

        entry = {
            "question": cleaned,
            "answer": answer,
            "cached": is_hit,
            "similarity": round(lookup.similarity, 3),
            "matched_question": lookup.matched_question if is_hit else None,
            "latency_ms": latency_ms,
        }
        _append_history(history, entry)
        return {**entry, "stats": cache_svc.get_stats()}

    @app.get("/", response_class=HTMLResponse)
    def root(request: Request):
        history = _get_history(request)
        stats = request.app.state.cache_service.get_stats()
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "history": history,
                "stats": stats,
                "model_name": config.GROQ_MODEL,
                "embedding_model": config.EMBEDDING_MODEL_NAME,
            },
        )

    @app.post("/api/chat")
    def api_chat(request: Request, payload: ChatRequest):
        result = _process_message(request, payload.message)
        return JSONResponse(result)

    @app.post("/api/chat/stream")
    def api_chat_stream(request: Request, payload: ChatRequest):
        cleaned = payload.message.strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Message cannot be empty.")

        cache_svc: SemanticCacheService = request.app.state.cache_service
        llm: GroqClient = request.app.state.llm_client
        history = _get_history(request)

        def event_generator():
            start = time.perf_counter()
            lookup = cache_svc.lookup(cleaned)

            if lookup.hit and lookup.answer is not None:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
                cache_svc.record_query(True, latency_ms)
                entry = {
                    "question": cleaned,
                    "answer": lookup.answer,
                    "cached": True,
                    "similarity": round(lookup.similarity, 3),
                    "matched_question": lookup.matched_question,
                    "latency_ms": latency_ms,
                }
                _append_history(history, entry)
                yield _sse("meta", {"cached": True, "similarity": entry["similarity"], "matched_question": lookup.matched_question})
                yield _sse("chunk", {"text": lookup.answer})
                yield _sse("done", {**entry, "stats": cache_svc.get_stats()})
                return

            yield _sse("meta", {"cached": False, "similarity": round(lookup.similarity, 3), "matched_question": None})
            messages = _build_messages(history, cleaned)
            chunks: List[str] = []
            try:
                for delta in llm.chat_stream(messages):
                    chunks.append(delta)
                    yield _sse("chunk", {"text": delta})
            except GroqClientError as exc:
                yield _sse("error", {"detail": str(exc)})
                return

            full_answer = "".join(chunks).strip()
            if full_answer:
                cache_svc.save(cleaned, full_answer, lookup.embedding)

            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            cache_svc.record_query(False, latency_ms)
            entry = {
                "question": cleaned,
                "answer": full_answer,
                "cached": False,
                "similarity": round(lookup.similarity, 3),
                "matched_question": None,
                "latency_ms": latency_ms,
            }
            _append_history(history, entry)
            yield _sse("done", {**entry, "stats": cache_svc.get_stats()})

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    @app.post("/chat", response_class=HTMLResponse)
    def chat_form(request: Request, user_message: str = Form(...)):
        _process_message(request, user_message)
        history = _get_history(request)
        stats = request.app.state.cache_service.get_stats()
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "history": history,
                "stats": stats,
                "model_name": config.GROQ_MODEL,
                "embedding_model": config.EMBEDDING_MODEL_NAME,
            },
        )

    @app.get("/api/stats")
    def api_stats(request: Request):
        return request.app.state.cache_service.get_stats()

    @app.post("/api/clear")
    def api_clear(request: Request):
        sid = _get_session_id(request)
        session_store[sid] = []
        return {"cleared": True}

    @app.post("/api/threshold")
    def api_threshold(request: Request, payload: ThresholdRequest):
        new_val = request.app.state.cache_service.set_threshold(payload.threshold)
        return {"similarity_threshold": new_val}

    @app.get("/api/cache")
    def api_list_cache(request: Request):
        cache_svc: SemanticCacheService = request.app.state.cache_service
        return {"entries": cache_svc.list_entries(), "stats": cache_svc.get_stats()}

    @app.post("/api/cache/seed")
    def api_seed_cache(request: Request):
        cache_svc: SemanticCacheService = request.app.state.cache_service
        added = cache_svc.seed_demo_entries()
        return {"added": added, "stats": cache_svc.get_stats()}

    @app.delete("/api/cache/{entry_id}")
    def api_delete_cache_entry(request: Request, entry_id: int):
        cache_svc: SemanticCacheService = request.app.state.cache_service
        cache_svc.delete_entry(entry_id)
        return {"deleted": entry_id, "stats": cache_svc.get_stats()}

    @app.get("/api/benchmarks")
    def api_benchmarks():
        return {"benchmarks": load_benchmarks(config.ROOT_DIR / "Experiments")}

    @app.get("/health")
    def health(request: Request):
        stats = request.app.state.cache_service.get_stats()
        return {
            "status": "ok",
            "llm_model": config.GROQ_MODEL,
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "cached_entries": stats["cached_entries"],
        }

    return app


app = create_app()
