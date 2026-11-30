import json
import logging
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from security import guard_input
from rag_engine import query_rag

# 1. Structured JSON Logger
logger = logging.getLogger("finguard")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
logger.addHandler(handler)


def log_event(event: str, **fields):
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    logger.info(json.dumps(payload))


# 2. In-Memory Metrics Store
metrics = {
    "total_requests": 0,
    "exact_hits": 0,
    "semantic_hits": 0,
    "misses": 0,
    "blocked_injections": 0,
    "pii_redactions": 0,
    "total_latency_ms": 0.0,
}

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="FinGuard Banking Support RAG API", version="1.0.0")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)


class QueryRequest(BaseModel):
    query: str


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "finguard-api"}


@app.get("/metrics")
def get_metrics():
    total = metrics["total_requests"]
    hits = metrics["exact_hits"] + metrics["semantic_hits"]
    return {
        **metrics,
        "cache_hit_ratio": round(hits / total, 3) if total else 0.0,
        "avg_latency_ms": round(metrics["total_latency_ms"] / total, 2) if total else 0.0,
    }


@app.post("/chat")
@limiter.limit("10/minute")
def chat(request: Request, body: QueryRequest):
    metrics["total_requests"] += 1

    try:
        safe_query, redacted_pii = guard_input(body.query)
    except HTTPException:
        metrics["blocked_injections"] += 1
        log_event("injection_blocked", client_ip=request.client.host)
        raise

    if redacted_pii:
        metrics["pii_redactions"] += len(redacted_pii)

    rag_result = query_rag(safe_query)
    status = rag_result["cache_status"]

    if status == "exact_hit":
        metrics["exact_hits"] += 1
    elif status.startswith("semantic_hit"):
        metrics["semantic_hits"] += 1
    else:
        metrics["misses"] += 1

    metrics["total_latency_ms"] += rag_result["latency_ms"]

    log_event(
        "chat_completed",
        client_ip=request.client.host,
        cache_status=status,
        latency_ms=rag_result["latency_ms"],
        redacted_pii=redacted_pii,
    )

    return {
        "sanitized_query": safe_query,
        "redacted_pii": redacted_pii,
        **rag_result,
    }