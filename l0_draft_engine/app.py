from __future__ import annotations
from .release_middleware import InferenceReleaseMiddleware

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
import tempfile
from pathlib import Path
from typing import Any, TypeVar

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from .config import Settings
from .engine import DraftEngine, DraftInputError, ModelUnavailableError
from .browser_engine import BrowserDraftEngine
from .http_common import (
    BodyLimitMiddleware, check_content_length, copy_wav_upload, parse_draft_form, parse_request_id,
    read_form,
)
from .inference_release import RELEASE_HEADER
from .inference_queue import DuplicateRequestIdError, InferenceQueue, QueueTicket
from .schemas import DraftResponse, DraftTimingRequest, TranscriptionResponse
from .enhancement import (
    EnhancementPayload, EnhancementResponse, copy_audio, parse_multipart, read_multipart,
)


T = TypeVar("T")
ALLOWED_ORIGIN_RE = r"^(?:https://dashboard\.babel\.audio|https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?)$"


class _EventLoopAdmissionGate:
    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        self._inflight = 0
        self._loop: asyncio.AbstractEventLoop | None = None

    def acquire(self) -> None:
        """Take one in-flight slot, or reject the request with 429."""
        loop = asyncio.get_running_loop()
        if self._loop is not loop:
            if self._inflight:
                raise RuntimeError("admission gate used from multiple event loops")
            self._loop = loop
        if self._inflight >= self._capacity:
            raise HTTPException(429, "too many in-flight requests", headers={"Retry-After": "5"})
        self._inflight += 1

    def release(self) -> None:
        if asyncio.get_running_loop() is not self._loop:
            raise RuntimeError("admission gate released from a different event loop")
        if self._inflight <= 0:
            raise RuntimeError("admission gate released without an acquired slot")
        self._inflight -= 1


async def _finish_cancelled_worker(task: asyncio.Task[Any]) -> None:
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
        except BaseException:
            break
    if task.done() and not task.cancelled():
        try:
            task.result()
        except BaseException:
            pass


async def _shielded(work: Awaitable[T]) -> T:
    """Await ``work`` to completion even when cancelled, then propagate the cancellation."""
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _finish_cancelled_worker(task)
        raise


async def _close_uploads(uploads: list[StarletteUploadFile]) -> None:
    await asyncio.gather(
        *(upload.close() for upload in uploads),
        return_exceptions=True,
    )


def _require_local_proxy(request: Request) -> None:
    if request.headers.get("x-babel-local-engine") != "1":
        raise HTTPException(403, "local proxy header is required")


def create_app(
    settings: Settings | None = None, engine: DraftEngine | None = None
) -> FastAPI:
    resolved_settings = settings or Settings.from_env()
    resolved_engine = engine or (BrowserDraftEngine(resolved_settings) if resolved_settings.inference_runtime == "c-denoise-webgpu" else DraftEngine(resolved_settings))
    inference_queue = InferenceQueue()
    admission_gate = _EventLoopAdmissionGate(
        resolved_settings.max_inflight_requests
    )

    @asynccontextmanager
    async def lifespan(_service: FastAPI) -> AsyncIterator[None]:
        try:
            if isinstance(resolved_engine, BrowserDraftEngine):
                await run_in_threadpool(resolved_engine.prepare)
            yield
        finally:
            await run_in_threadpool(resolved_engine.close)

    service = FastAPI(
        title="Babel Local Drafting Engine", version="1.0.0", lifespan=lifespan
    )
    service.add_middleware(
        BodyLimitMiddleware, max_bytes=resolved_settings.max_request_bytes
    )
    service.add_middleware(InferenceReleaseMiddleware, enforced=resolved_settings.require_current_release)
    service.add_middleware(
        CORSMiddleware,
        allow_origin_regex=ALLOWED_ORIGIN_RE,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=[
            "Content-Type",
            "X-Babel-Local-Engine",
            "X-Babel-Request-Id",
            RELEASE_HEADER,
        ],
        expose_headers=["Retry-After"],
        max_age=600,
    )
    service.state.settings = resolved_settings
    service.state.engine = resolved_engine
    service.state.inference_queue = inference_queue

    async def run_inference(request_id: str, call: Callable[[QueueTicket], T]) -> T:
        """Run ``call`` off the event loop once this request reaches the head of the FIFO queue."""
        try:
            ticket = inference_queue.register(request_id)
        except DuplicateRequestIdError as exc:
            raise HTTPException(409, "request ID is already registered") from exc
        try:
            await ticket.ready.wait()
            worker = asyncio.create_task(run_in_threadpool(call, ticket))
        except BaseException:
            inference_queue.abandon(ticket)
            raise
        try:
            return await _shielded(worker)
        except DraftInputError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ModelUnavailableError as exc:
            raise HTTPException(503, str(exc)) from exc
        finally:
            inference_queue.complete(ticket)

    @service.get("/health")
    def health() -> dict[str, object]:
        return resolved_engine.health()

    @service.get("/v1/queue/{request_id}")
    async def queue_status(request_id: str) -> dict[str, object]:
        status = inference_queue.status(request_id)
        if status is None:
            raise HTTPException(status_code=404, detail="request ID not found")
        return status.as_dict()

    @service.post("/v1/transcribe", response_model=TranscriptionResponse)
    async def transcribe(request: Request) -> TranscriptionResponse:
        _require_local_proxy(request)
        request_id = parse_request_id(request)
        check_content_length(request, resolved_settings.max_request_bytes)
        admission_gate.acquire()
        uploads: list[StarletteUploadFile] = []
        try:
            with resolved_engine.model_session():
                form = await read_form(request)
                uploads = [
                    value
                    for _, value in form.multi_items()
                    if isinstance(value, StarletteUploadFile)
                ]
                payload, _, files = parse_draft_form(form)
                with tempfile.TemporaryDirectory(prefix="babel-local-engine-") as temporary:
                    paths: dict[str, Path] = {}
                    for index, track in enumerate(payload.tracks):
                        destination = Path(temporary) / f"track-{index}.wav"
                        upload = files[track.fieldName]
                        await copy_wav_upload(
                            upload,
                            destination,
                            resolved_settings.max_track_bytes,
                            resolved_settings.max_audio_seconds,
                        )
                        await upload.close()
                        uploads.remove(upload)
                        paths[track.lane] = destination
                    return await run_inference(
                        request_id, lambda _ticket: resolved_engine.transcribe(payload, paths)
                    )
        finally:
            try:
                await _shielded(_close_uploads(uploads))
            finally:
                admission_gate.release()

    @service.post("/v1/enhance", response_class=EnhancementResponse)
    async def enhance(request: Request) -> EnhancementResponse:
        _require_local_proxy(request)
        if not isinstance(resolved_engine, BrowserDraftEngine):
            raise HTTPException(503, "enhancement requires the trusted WebGPU runtime")
        request_id = parse_request_id(request)
        check_content_length(request, resolved_settings.max_request_bytes)
        admission_gate.acquire()
        uploads: list[StarletteUploadFile] = []
        temporary = None
        handed_off = False
        cleaned = False

        async def cleanup(_sent: bool = False) -> None:
            nonlocal cleaned
            if cleaned:
                return
            cleaned = True
            try:
                await _shielded(_close_uploads(uploads))
            finally:
                try:
                    if temporary is not None:
                        temporary.cleanup()
                finally:
                    admission_gate.release()

        try:
            form = await read_multipart(request)
            uploads = [value for _, value in form.multi_items() if isinstance(value, StarletteUploadFile)]
            payload, files = parse_multipart(form, EnhancementPayload)
            temporary = tempfile.TemporaryDirectory(prefix="babel-enhancement-")
            directory = Path(temporary.name)
            paths, outputs = {}, {}
            for index, track in enumerate(payload.tracks):
                path = directory / f"original-{index}.wav"
                await copy_audio(files[track.fieldName], path, track,
                                 max_bytes=resolved_settings.max_track_bytes,
                                 max_seconds=resolved_settings.max_audio_seconds)
                paths[track.fieldName] = path
                outputs[track.fieldName] = directory / f"enhanced-{index}.wav"
            loop = asyncio.get_running_loop()
            result = await run_inference(request_id, lambda ticket: resolved_engine.enhance(
                payload, paths, outputs,
                lambda update: loop.call_soon_threadsafe(inference_queue.update_progress, ticket, update),
            ))
            response = EnhancementResponse(payload, result, outputs, cleanup)
            handed_off = True
            return response
        finally:
            if not handed_off:
                await cleanup()

    @service.post("/v1/draft", response_model=DraftResponse)
    async def draft(request: Request, body: DraftTimingRequest) -> DraftResponse:
        _require_local_proxy(request)
        request_id = parse_request_id(request)
        admission_gate.acquire()
        try:
            with resolved_engine.model_session():
                return await run_inference(
                    request_id, lambda _ticket: resolved_engine.draft(body.timing, body.options)
                )
        finally:
            admission_gate.release()

    return service


app = create_app()


def main() -> None:
    settings = app.state.settings
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
