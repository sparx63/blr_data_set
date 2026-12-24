"""Security headers, payload size guard, sliding-window rate limiter, CORS, and error redaction."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from src.config_loader import AppConfig

_LOGGER = logging.getLogger("beyond_the_canopy.api")
MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024
_RATE_WINDOW_S = 60.0
_POST_RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_POST_PER_MIN", "30"))
_MEDIA_RATE_LIMIT_MAX = int(os.getenv("RATE_LIMIT_MEDIA_PER_MIN", "240"))
_RATE_LOCK = threading.Lock()
_POST_RATE_LOG: dict[str, list[float]] = {}
_MEDIA_RATE_LOG: dict[str, list[float]] = {}

_STRICT_API_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "connect-src 'self' https://beyond-the-canopy.onrender.com; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_SWAGGER_DOCS_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.jsdelivr.net; "
    "font-src 'self' data: https://cdn.jsdelivr.net; "
    "connect-src 'self'; object-src 'none'; frame-ancestors 'none'"
)


def consume_rate_bucket(
    store: dict[str, list[float]],
    key: str,
    limit: int,
    window_s: float = _RATE_WINDOW_S,
) -> int | None:
    """Sliding-window per-IP rate limiter; returns Retry-After seconds when exceeded."""
    now = time.monotonic()
    with _RATE_LOCK:
        recent = [t for t in store.get(key, []) if now - t < window_s]
        if len(recent) >= limit:
            store[key] = recent
            return max(1, int(window_s - (now - recent[0])) + 1)
        recent.append(now)
        store[key] = recent
    return None


def reset_rate_limits(speak_rate_lock: threading.Lock, speak_rate_log: dict[str, list[float]]) -> None:
    """Clear in-memory sliding-window rate-limit buckets."""
    with _RATE_LOCK:
        _POST_RATE_LOG.clear()
        _MEDIA_RATE_LOG.clear()
    with speak_rate_lock:
        speak_rate_log.clear()


def _compute_weak_etag(path: Path) -> str | None:
    try:
        st = path.stat()
        return f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
    except OSError:
        return None


def register_security_middleware(
    app: FastAPI,
    cfg: AppConfig,
    post_limit_getter=None,
    etag_resolver: Callable[[str], Path | None] | None = None,
) -> None:
    """Attach GZip compression, ETag/Cache-Control, body-cap, rate-limit, OWASP headers, error redaction, and CORS."""

    @app.middleware("http")
    async def _security_and_abuse_middleware(request: Request, call_next):
        path = request.url.path
        client_ip = (request.client.host if request.client else None) or "unknown"

        cl_hdr = request.headers.get("content-length")
        if cl_hdr:
            try:
                if int(cl_hdr) > MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds {MAX_REQUEST_BODY_BYTES // (1024 * 1024)} MB limit"},
                    )
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})

        if request.method == "POST" and path != "/api/speak":
            eff_limit = post_limit_getter() if post_limit_getter is not None else _POST_RATE_LIMIT_MAX
            retry = consume_rate_bucket(_POST_RATE_LOG, f"post:{client_ip}:{path}", eff_limit)
            if retry is not None:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded; please retry shortly."},
                    headers={"Retry-After": str(retry)},
                )
        elif request.method == "GET" and (
            path.startswith(("/api/media/", "/media/"))
            and path != "/api/media/attribution"
            and not path.startswith("/api/media/status/")
        ):
            retry = consume_rate_bucket(_MEDIA_RATE_LOG, f"media:{client_ip}", _MEDIA_RATE_LIMIT_MAX)
            if retry is not None:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Media rate limit exceeded; please retry shortly."},
                    headers={"Retry-After": str(retry)},
                )

        # Conditional 304 fast-path for precomputed read-only analytics/ghost GET endpoints
        etag_val: str | None = None
        if request.method == "GET" and etag_resolver is not None:
            backing_file = etag_resolver(path)
            if backing_file is not None:
                etag_val = _compute_weak_etag(backing_file)
                inm = (request.headers.get("if-none-match") or "").strip()
                if etag_val and inm and etag_val in {t.strip() for t in inm.split(",")}:
                    not_mod = Response(status_code=304)
                    not_mod.headers["ETag"] = etag_val
                    not_mod.headers["Cache-Control"] = "public, max-age=60, stale-while-revalidate=300"
                    not_mod.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
                    not_mod.headers["X-Content-Type-Options"] = "nosniff"
                    not_mod.headers["X-Frame-Options"] = "DENY"
                    not_mod.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
                    return not_mod

        response = await call_next(request)

        is_docs = path in {"/docs", "/redoc", "/docs/oauth2-redirect"}
        is_cross_origin_resource = path.startswith(("/api/", "/media/"))
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        response.headers.setdefault(
            "Cross-Origin-Resource-Policy",
            "cross-origin" if is_cross_origin_resource else "same-origin",
        )
        response.headers.setdefault("Content-Security-Policy", _SWAGGER_DOCS_CSP if is_docs else _STRICT_API_CSP)
        if etag_val and response.status_code == 200:
            response.headers.setdefault("ETag", etag_val)
            response.headers.setdefault("Cache-Control", "public, max-age=60, stale-while-revalidate=300")
        elif path.startswith("/api/") and request.method == "GET":
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(Exception)
    async def _redacted_unhandled_exception_handler(request: Request, exc: Exception):
        err_id = uuid.uuid4().hex[:10]
        _LOGGER.exception("Unhandled API error [%s] at %s", err_id, request.url.path, exc_info=exc)
        if os.getenv("BEYOND_CANOPY_DEBUG", "0").strip() == "1":
            return JSONResponse(status_code=500, content={"detail": str(exc), "error_id": err_id})
        return JSONResponse(status_code=500, content={"detail": "Internal server error", "error_id": err_id})

    app.add_middleware(GZipMiddleware, minimum_size=500)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_origin_regex=cfg.server.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Review-Token", "Range", "If-None-Match"],
        expose_headers=["ETag", "Content-Range", "Accept-Ranges", "Content-Length", "Retry-After"],
    )
