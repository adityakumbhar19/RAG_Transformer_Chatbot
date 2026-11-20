"""Redis answer cache for Cognis.

Why: the slow part of every question is the local LLM writing the answer.
If the same question was already answered, we can return the saved answer
from Redis in milliseconds instead of generating it again.

Safety rules built in:
  * Cache keys include a "corpus version". It is bumped whenever a PDF is
    ingested or deleted, so answers never go stale after the documents change.
  * Keys also include the model/chunking settings, so changing config.py
    never serves answers made with different settings.
  * If Redis is down, missing, or the `redis` package isn't installed, every
    function quietly does nothing and the app behaves exactly as before.
"""
import hashlib
import re
import time

import config

try:
    import redis
except ImportError:  # package not installed -> cache stays off
    redis = None

PREFIX = "cognis"
CACHE_SCHEMA_VERSION = "complete-context-v5"
VERSION_KEY = f"{PREFIX}:corpus_version"
HITS_KEY = f"{PREFIX}:stats:hits"
MISSES_KEY = f"{PREFIX}:stats:misses"
_RETRY_SECONDS = 15   # after a failed connection, wait this long before trying again

_client = None
_retry_at = 0.0


def _get_client():
    """Returns a connected Redis client, or None if the cache is unavailable."""
    global _client, _retry_at
    if not config.CACHE_ENABLED or redis is None:
        return None
    if _client is not None:
        return _client
    if time.time() < _retry_at:
        return None
    try:
        opts = dict(decode_responses=True, socket_connect_timeout=1, socket_timeout=1)
        try:
            # Newer redis-py retries failed connections with back-off (~3s stall).
            # A cache should fail fast instead, so retries are switched off.
            from redis.backoff import NoBackoff
            from redis.retry import Retry
            opts["retry"] = Retry(NoBackoff(), 0)
        except Exception:
            pass
        if config.REDIS_URL:
            client = redis.Redis.from_url(config.REDIS_URL, **opts)
        else:
            client = redis.Redis(
                host=config.REDIS_HOST, port=config.REDIS_PORT, db=config.REDIS_DB, **opts
            )
        client.ping()
        _client = client
    except Exception:
        _retry_at = time.time() + _RETRY_SECONDS
        return None
    return _client


def _safe(fn, default=None):
    """Runs fn(client). Any Redis problem just returns `default` instead of crashing the app."""
    global _client, _retry_at
    client = _get_client()
    if client is None:
        return default
    try:
        return fn(client)
    except Exception:
        _client = None
        _retry_at = time.time() + _RETRY_SECONDS
        return default


def is_available() -> bool:
    return bool(_safe(lambda c: c.ping(), False))


def _settings_fingerprint() -> str:
    parts = [
        CACHE_SCHEMA_VERSION,
        config.LLM_MODEL, config.EMBED_MODEL, config.TOP_K, config.MAX_NEW_TOKENS,
        config.TEMPERATURE, config.CHUNK_SIZE, config.CHUNK_OVERLAP,
        config.USE_DYNAMIC_QUANTIZATION,
        config.MIN_RELEVANCE_SCORE, config.HYBRID_ENABLED,
        config.RETRIEVE_CANDIDATES, config.RERANK_ENABLED, config.RERANK_MODEL,
        config.QUERY_EXPANSION_ENABLED, config.QUERY_EXPANSION_COUNT,
        config.QUERY_EXPANSION_MODE,
        config.MULTI_QUERY_WORKERS,
    ]
    return "|".join(str(p) for p in parts)


def normalize(question: str) -> str:
    """'What is RAG ?' and 'what is rag' should hit the same cache entry."""
    q = question.strip().lower()
    q = re.sub(r"\s+", " ", q)
    return q.rstrip("?.! ")


def make_key(question: str, methods=None, filters=None):
    """Builds the cache key for a question, or None if Redis is unavailable.
    Build it ONCE per question and reuse it for the lookup and the save, so an
    answer generated from old documents can never be saved under a newer version."""
    version = _safe(lambda c: c.get(VERSION_KEY) or "0")
    if version is None:
        return None
    selected_methods = "|".join(sorted(str(method) for method in (methods or [])))
    selected_filters = "|".join(
        f"{key}={value}" for key, value in sorted((filters or {}).items())
    )
    raw = (
        f"{_settings_fingerprint()}||methods:{selected_methods}||"
        f"filters:{selected_filters}||{normalize(question)}"
    )
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return f"{PREFIX}:answer:v{version}:{digest}"


def get_answer(key):
    """Returns the cached answer text, or None on a miss."""
    if key is None:
        return None
    value = _safe(lambda c: c.get(key))
    _safe(lambda c: c.incr(HITS_KEY if value is not None else MISSES_KEY))
    return value


def store_answer(key, answer: str) -> None:
    if key is None or not answer or not answer.strip():
        return
    _safe(lambda c: c.set(key, answer, ex=config.CACHE_TTL_SECONDS))


def _delete_answers(client) -> int:
    count = 0
    for k in client.scan_iter(f"{PREFIX}:answer:*", count=500):
        client.delete(k)
        count += 1
    return count


def bump_corpus_version() -> None:
    """Call whenever PDFs are added, replaced, or deleted. Invalidates all cached answers."""
    def _do(client):
        client.incr(VERSION_KEY)
        _delete_answers(client)
    _safe(_do)


def clear() -> int:
    """Manually wipes every cached answer and the hit/miss counters."""
    def _do(client):
        n = _delete_answers(client)
        client.delete(HITS_KEY, MISSES_KEY)
        return n
    return _safe(_do, 0)


def stats():
    """Returns {'hits': int, 'misses': int} or None if Redis is unavailable."""
    def _do(client):
        hits, misses = client.mget(HITS_KEY, MISSES_KEY)
        return {"hits": int(hits or 0), "misses": int(misses or 0)}
    return _safe(_do)
