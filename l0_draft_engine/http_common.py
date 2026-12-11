"""Request admission helpers of the public coordinator."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import uuid
import wave

from fastapi import HTTPException, Request
from starlette.datastructures import UploadFile
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CHUNK_BYTES = 1024 * 1024
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")


class BodyTooLarge(HTTPException):
    """An HTTPException so FastAPI body parsing re-raises it as 413 instead of a 400 parse error."""

    def __init__(self) -> None:
        super().__init__(413, "request exceeds size limit")


class BodyLimitMiddleware:
    """Count streamed body bytes, so chunked uploads without Content-Length are bounded too."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    def limit(self, scope: Scope) -> int:
        return self.max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.limit(scope)
        count = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal count
            message = await receive()
            if message["type"] == "http.request":
                count += len(message.get("body", b""))
                if count > limit:
                    raise BodyTooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except BodyTooLarge:
            if started:
                raise
            await JSONResponse({"detail": "request exceeds size limit"}, status_code=413)(scope, receive, send)


def require_local_proxy(request: Request) -> None:
    if request.headers.get("x-babel-local-engine") != "1":
        raise HTTPException(403, "local proxy header is required")


def parse_request_id(request: Request) -> str:
    if "x-babel-request-id" not in request.headers:
        return str(uuid.uuid4())
    value = request.headers["x-babel-request-id"]
    if not value or len(value) > 128 or not REQUEST_ID_RE.fullmatch(value):
        raise HTTPException(400, "X-Babel-Request-Id must be a nonempty safe identifier of at most 128 characters")
    return value


def check_content_length(request: Request, maximum: int) -> None:
    raw = request.headers.get("content-length")
    if raw is None:
        return
    try:
        length = int(raw)
    except ValueError as exc:
        raise HTTPException(400, "invalid Content-Length") from exc
    if length < 0:
        raise HTTPException(400, "invalid Content-Length")
    if length > maximum:
        raise HTTPException(413, "request exceeds size limit")


async def copy_wav_upload(upload: UploadFile, path: Path, limit: int, max_seconds: float) -> str:
    """Copy one bounded mono uncompressed WAV upload and return its SHA-256."""
    size = 0
    digest = hashlib.sha256()
    with path.open("xb") as output:
        while chunk := await upload.read(CHUNK_BYTES):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "audio track exceeds size limit")
            digest.update(chunk)
            output.write(chunk)
    if not size:
        raise HTTPException(422, "audio track is empty")
    try:
        with wave.open(str(path), "rb") as audio:
            if audio.getnchannels() != 1:
                raise HTTPException(422, "each audio track must be mono")
            if audio.getcomptype() != "NONE":
                raise HTTPException(422, "audio tracks must be uncompressed WAV")
            if audio.getnframes() <= 0 or audio.getframerate() <= 0:
                raise HTTPException(422, "audio tracks must have positive duration")
            if audio.getnframes() / audio.getframerate() > max_seconds:
                raise HTTPException(413, "audio track exceeds duration limit")
    except HTTPException:
        raise
    except (EOFError, OSError, wave.Error) as exc:
        raise HTTPException(422, "each audio track must be a valid WAV file") from exc
    return digest.hexdigest()
