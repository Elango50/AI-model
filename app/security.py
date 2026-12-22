"""Local API hardening: per-install token for every state-changing call + Host/Origin allow-list (anti CSRF / DNS-rebinding).

The token lives in data/api_token.txt (or COCKPIT_API_TOKEN). The cockpit page embeds it as a <meta> tag; a cross-origin page
cannot read it (same-origin policy) and cannot spoof Host/Origin, so it cannot arm live orders or place trades.
"""
from __future__ import annotations

import hmac
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

TOKEN_FILE = Path(__file__).resolve().parents[1] / "data" / "api_token.txt"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "[::1]", "testserver"}


def get_token() -> str:
    env = os.getenv("COCKPIT_API_TOKEN", "").strip()
    if env:
        return env
    if TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if t:
            return t
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    t = secrets.token_urlsafe(32)
    TOKEN_FILE.write_text(t, encoding="utf-8")
    return t


def _host_ok(host_header: str) -> bool:
    h = host_header.rsplit(":", 1)[0] if not host_header.startswith("[") else host_header.split("]")[0] + "]"
    return h.lower() in ALLOWED_HOSTS


def _origin_ok(origin: str | None) -> bool:
    if not origin or origin == "null":
        return origin is None
    host = origin.split("://", 1)[-1]
    return _host_ok(host)


class AuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, token: str):
        super().__init__(app)
        self.token = token

    async def dispatch(self, request, call_next):
        if not _host_ok(request.headers.get("host", "")):
            return JSONResponse({"detail": "bad host"}, status_code=403)
        if request.method not in SAFE_METHODS:
            if not _origin_ok(request.headers.get("origin")):
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
            if not hmac.compare_digest(request.headers.get("x-api-token", ""), self.token):
                return JSONResponse({"detail": "missing or invalid API token"}, status_code=401)
        return await call_next(request)


def ws_authorized(ws: WebSocket, token: str) -> bool:
    return (_host_ok(ws.headers.get("host", "")) and _origin_ok(ws.headers.get("origin"))
            and hmac.compare_digest(ws.query_params.get("token", ""), token))


def install(app: FastAPI) -> str:
    token = get_token()
    app.add_middleware(AuthMiddleware, token=token)
    return token
