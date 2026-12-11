"""Lightweight public coordinator: official inference before GPU volunteer fallback.

Run with ``uvicorn l0_draft_engine.coordinator:app`` after installing
``requirements-coordinator.txt``. Keep one uvicorn process: leases and status
are deliberately in-memory and cannot be shared between processes.
Enhancement verifies official GPU capability before dispatch, then uses the same
worker registry without the timing cache. Its owner capability protects status;
temporary WAVs survive only until response completion or owner disconnection.
"""

from __future__ import annotations
from .release_middleware import InferenceReleaseMiddleware

import asyncio
from contextlib import ExitStack, asynccontextmanager
from collections import OrderedDict, deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from functools import cached_property
import hashlib
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import tempfile
import time
from typing import Annotated, BinaryIO, Literal, TypeVar
from urllib.parse import quote
import uuid
import wave

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from starlette.datastructures import UploadFile
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.types import Message, Receive, Scope, Send

from .http_common import (
    CHUNK_BYTES, BodyLimitMiddleware, check_content_length, copy_wav_upload,
    parse_draft_form, parse_request_id, read_form, require_local_proxy,
)
from .schemas import DraftOptions, DraftPayload, DraftResponse, TranscriptionResponse
from .enhancement import (
    ClientId, EnhancementModel, EnhancementPayload, EnhancementProgress, EnhancementResponse,
    EnhancementResult, PAYLOAD_BYTES, copy_audio as copy_enhancement_audio,
    parse_multipart as parse_enhancement_multipart, read_multipart as read_enhancement_multipart,
)
from .inference_release import RELEASE_ID, RELEASE, RELEASE_HEADERS, RELEASE_HEADER, validate_punctuated_timing
from .e2e_swarm import (E2EModel, E2EPayload, E2EProgress, OPERATIONS as E2E_OPERATIONS, LegacyE2EModel,
                        serves as e2e_serves, validate_result as validate_e2e_result, mount_routes as mount_e2e_routes)


ALLOWED_ORIGIN_RE = (
    r"^(?:chrome-extension://[a-p]{32}|https://dashboard\.babel\.audio|"
    r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?)$"
)
WORKER_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_LEASE_BYTES = 64 * 1024
ACCESS_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{43,128}$")
RECENT_WORKER_POLL_SECONDS = 3.0
# Idle volunteers poll every 3 s; one silent for this long is not counted on to take a queued denoise job.
VOLUNTEER_AT_HAND_SECONDS = 10.0
# How often a denoise job waiting past queue_seconds checks that such a volunteer is still there.
QUEUE_RECHECK_SECONDS = 5.0
# One denoise request tries at most this many volunteers.
ENHANCE_ATTEMPTS = 3
# A volunteer is banned from denoising at this many failures in a row on work another volunteer completed.
BAN_STRIKES = 2
BAN_MAX_SECONDS = 24 * 60 * 60.0
# uvicorn's configured logger: these lines land in the service log beside the access log.
log = logging.getLogger("uvicorn.error")
# Coordinator-to-trusted-backend calls; request-scoped calls add X-Babel-Request-Id.
BACKEND_HEADERS = {**RELEASE_HEADERS, "X-Babel-Local-Engine": "1"}
T = TypeVar("T")


def _positive_env(name: str, default: int) -> int:
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _flag_env(name: str) -> bool:
    raw = os.environ.get(name, "0").strip()
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return raw == "1"


def _env_urls(raw: str) -> tuple[str, ...]:
    return tuple(url.strip().rstrip("/") for url in raw.split(",") if url.strip())


def _http_urls(urls: tuple[str, ...]) -> bool:
    return all(httpx.URL(url).scheme in ("http", "https") and httpx.URL(url).host for url in urls)


# Settings field -> environment variable holding a positive integer override.
POSITIVE_ENV = {
    "max_track_bytes": "COORDINATOR_MAX_TRACK_BYTES",
    "max_request_bytes": "COORDINATOR_MAX_REQUEST_BYTES",
    "max_inflight_requests": "COORDINATOR_MAX_INFLIGHT_REQUESTS",
    "max_audio_seconds": "COORDINATOR_MAX_AUDIO_SECONDS",
    "queue_seconds": "COORDINATOR_QUEUE_SECONDS",
    "lease_seconds": "COORDINATOR_LEASE_SECONDS",
    "enhance_queue_seconds": "COORDINATOR_ENHANCE_QUEUE_SECONDS",
    "lease_silence_seconds": "COORDINATOR_LEASE_SILENCE_SECONDS",
    "ban_seconds": "COORDINATOR_BAN_SECONDS",
    "worker_idle_seconds": "COORDINATOR_WORKER_IDLE_SECONDS",
    "backend_timeout_seconds": "COORDINATOR_BACKEND_TIMEOUT_SECONDS",
    "request_timeout_seconds": "COORDINATOR_REQUEST_SECONDS",
    "cache_max_bytes": "COORDINATOR_CACHE_MAX_BYTES",
    "max_workers": "COORDINATOR_MAX_WORKERS",
}


@dataclass(frozen=True)
class CoordinatorSettings:
    backend_urls: tuple[str, ...] = (
        "http://127.0.0.1:18767",
        "http://127.0.0.1:28767",
        "http://127.0.0.1:38767",
    )
    max_track_bytes: int = 240 * 1024 * 1024
    max_request_bytes: int = 500 * 1024 * 1024
    max_inflight_requests: int = 8
    max_audio_seconds: float = 4 * 60 * 60
    queue_seconds: float = 15.0
    # Denoise jobs wait this long instead while a volunteer that could take them is registered but busy.
    enhance_queue_seconds: float = 60.0
    lease_seconds: float = 480.0
    # A denoise lease with no volunteer request or audio transfer for this long goes back to the queue.
    lease_silence_seconds: float = 60.0
    # First denoise ban of a volunteer that keeps failing work others complete; doubles on each repeat.
    ban_seconds: float = 1800.0
    worker_idle_seconds: float = 45.0
    max_workers: int = 256
    backend_timeout_seconds: float = 900.0
    request_timeout_seconds: float = 895.0  # below the public Apache 900-second timeout
    cache_dir: Path = field(default_factory=lambda: Path.home() / ".cache" / "babel" / "timing")
    cache_max_bytes: int = 4 * 1024**3
    require_current_release: bool = False
    e2e_model: E2EModel | None = None
    # A protocol-v1 (CTC-text) release kept for timing only, for clients that negotiate it; never drafting.
    e2e_legacy_model: LegacyE2EModel | None = None
    e2e_backend_urls: tuple[str, ...] = ()
    e2e_remote_key: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if not self.backend_urls or not _http_urls(self.backend_urls):
            raise ValueError("backend_urls must contain HTTP(S) base URLs")
        if self.max_track_bytes <= 0 or self.max_request_bytes <= 2 * self.max_track_bytes:
            raise ValueError("max_request_bytes must exceed two track limits")
        if not 1 <= self.max_inflight_requests <= 64:
            raise ValueError("max_inflight_requests must be between 1 and 64")
        if min(self.max_audio_seconds, self.queue_seconds, self.enhance_queue_seconds, self.lease_seconds,
               self.lease_silence_seconds, self.ban_seconds, self.worker_idle_seconds,
               self.backend_timeout_seconds, self.request_timeout_seconds) <= 0:
            raise ValueError("coordinator timeouts must be positive")
        if self.queue_seconds + self.lease_seconds >= self.request_timeout_seconds:
            raise ValueError("request timeout must leave time for official inference and swarm fallback")
        if not 0 < self.cache_max_bytes <= 4 * 1024**3:
            raise ValueError("cache_max_bytes must be between 1 byte and 4 GiB")
        if self.max_workers <= 0:
            raise ValueError("max_workers must be positive")
        if not _http_urls(self.e2e_backend_urls):
            raise ValueError("e2e_backend_urls must contain HTTP(S) base URLs")
        if self.e2e_legacy_model is not None and (
                self.e2e_model is None or self.e2e_legacy_model.release == self.e2e_model.release):
            raise ValueError("a legacy E2E timing release needs a different current E2E release")

    @classmethod
    def from_env(cls) -> CoordinatorSettings:
        urls = os.environ.get("COORDINATOR_BACKEND_URLS")
        defaults = cls()
        model_file = os.environ.get("COORDINATOR_E2E_MODEL_FILE")
        legacy_file = os.environ.get("COORDINATOR_E2E_LEGACY_MODEL_FILE")
        key_file = os.environ.get("COORDINATOR_E2E_KEY_FILE")
        return cls(
            require_current_release=_flag_env("COORDINATOR_REQUIRE_CURRENT_RELEASE"),
            backend_urls=_env_urls(urls) if urls is not None else defaults.backend_urls,
            **{name: _positive_env(env, int(getattr(defaults, name))) for name, env in POSITIVE_ENV.items()},
            cache_dir=Path(os.environ.get("COORDINATOR_CACHE_DIR", defaults.cache_dir)),
            e2e_model=E2EModel.model_validate_json(Path(model_file).read_text()) if model_file else None,
            e2e_legacy_model=LegacyE2EModel.model_validate_json(Path(legacy_file).read_text()) if legacy_file else None,
            e2e_backend_urls=_env_urls(os.environ.get("COORDINATOR_E2E_BACKEND_URLS", "")),
            e2e_remote_key=Path(key_file).read_text().strip() if key_file else "",
        )


class WorkerBodyLimitMiddleware(BodyLimitMiddleware):
    """Bound JSON bodies tightly; owner audio uploads (including Original audio re-sent with an E2E draft)
    and multipart WAV completions use the request limit."""

    def limit(self, scope: Scope) -> int:
        path = scope["path"]
        multipart = dict(scope.get("headers", [])).get(b"content-type", b"").lower().startswith(b"multipart/form-data")
        if multipart and (path == "/v1/e2e/draft" or (path.startswith("/v1/jobs/") and path.endswith("/complete"))):
            return self.max_bytes
        if (path.startswith(("/v1/workers/", "/v1/jobs/"))
                or path in ("/v1/draft", "/v1/timing/lookup", "/v1/e2e/draft", "/v1/e2e/timing/lookup")):
            return WORKER_BODY_BYTES
        return self.max_bytes


def _access_token(request: Request, *, required: bool = True) -> str | None:
    authorization = request.headers.get("authorization", "")
    token = authorization[7:] if authorization.startswith("Bearer ") else ""
    if not ACCESS_TOKEN_RE.fullmatch(token):
        if not required:
            return None
        raise HTTPException(401, "timing bearer token is required")
    return token


def _public_address(request: Request) -> str | None:
    """The volunteer's address as the proxy reports it, or None unless it is a public one: a loopback or
    private address is the proxy itself, and a ban on it would cover every volunteer behind it."""
    try:
        address = ipaddress.ip_address(request.client.host if request.client else "")
    except ValueError:
        return None
    return str(address) if address.is_global else None


class TaskBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    taskId: str = Field(min_length=1, max_length=256)
    options: DraftOptions | None = None

    @field_validator("taskId")
    @classmethod
    def valid_task_id(cls, value: str) -> str:
        return DraftPayload.valid_task_id(value)


class RegisterBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    modelBundleSchema: Literal["babel-browser-model-bundle-v3"]
    protocolVersion: Literal[3]
    modelRelease: str
    clientId: ClientId | None = None
    maxLeaseBytes: int = Field(default=DEFAULT_LEASE_BYTES, ge=DEFAULT_LEASE_BYTES,
                               le=WORKER_BODY_BYTES, strict=True)
    operations: list[Literal["transcribe", "draft", "enhance", "e2e-transcribe", "e2e-draft"]] = Field(
        default_factory=lambda: ["transcribe", "draft"], min_length=1, max_length=5,
    )
    enhancementModel: EnhancementModel | None = None
    e2eModel: Annotated[E2EModel | LegacyE2EModel, Field(discriminator="protocol")] | None = None

    @model_validator(mode="after")
    def consistent_capabilities(self) -> RegisterBody:
        if len(set(self.operations)) != len(self.operations):
            raise ValueError("worker operations must be distinct")
        if ("enhance" in self.operations) != (self.enhancementModel is not None):
            raise ValueError("enhancement operation requires exactly one model capability")
        replacement_operations = set(self.operations) & E2E_OPERATIONS
        if bool(replacement_operations) != (self.e2eModel is not None):
            raise ValueError("shared E2E operations require their model capability")
        if isinstance(self.e2eModel, E2EModel) and replacement_operations != (
            E2E_OPERATIONS if self.e2eModel.llm is not None else {"e2e-transcribe"}
        ):
            raise ValueError("shared E2E advertises timing, and drafting exactly when its LLM text decoder is proved")
        return self

    @field_validator("modelRelease")
    @classmethod
    def current_model_release(cls, value: str) -> str:
        if value != RELEASE_ID:
            raise ValueError("worker model update is required")
        return value


class WorkerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workerId: str
    token: str


class LeaseBody(WorkerBody):
    leaseToken: str


class CompleteBody(LeaseBody):
    result: dict[str, object] | None = None
    error: str | None = None

    @model_validator(mode="after")
    def one_outcome(self) -> CompleteBody:
        if (self.result is None) == (self.error is None):
            raise ValueError("exactly one of result or error is required")
        return self


class EnhancementCompleteBody(LeaseBody):
    result: EnhancementResult


class ProgressBody(LeaseBody):
    progress: EnhancementProgress | E2EProgress


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _timing_key(task_id: str, token: str) -> tuple[str, str]:
    return task_id, _token_digest(token)


def _remaining(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _behind(progress: EnhancementProgress, shown: EnhancementProgress) -> bool:
    """Whether the owner's client, having seen ``shown``, would reject ``progress`` as a regression."""
    ranks = ("loading-model", "enhancing", "encoding")
    return progress.trackIndex < shown.trackIndex or (progress.trackIndex == shown.trackIndex and (
        progress.completedChunks < shown.completedChunks
        or (shown.totalChunks > 0 and progress.totalChunks != shown.totalChunks)
        or ranks.index(progress.phase) < ranks.index(shown.phase)
    ))


async def until_disconnect(request: Request, work: Coroutine[object, object, T], detail: str) -> T:
    """Await ``work`` unless the owner disconnects first (HTTP 499); always cancels both sides."""
    async def disconnected() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    waiting, disconnect = asyncio.create_task(work), asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait((waiting, disconnect), return_when=asyncio.FIRST_COMPLETED)
        if disconnect in done:
            raise HTTPException(499, detail)
        return await waiting
    finally:
        waiting.cancel()
        disconnect.cancel()
        await asyncio.gather(waiting, disconnect, return_exceptions=True)


def _timing_input_digest(payload: DraftPayload, audio_digests: tuple[str, ...]) -> str:
    identity = {
        "tracks": [(track.lane, digest) for track, digest in zip(payload.tracks, audio_digests, strict=True)],
        "preprocessing": payload.options.preprocessing if payload.options is not None else None,
    }
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


@dataclass
class TimingFlight:
    input_digest: str
    result: asyncio.Future[TranscriptionResponse | None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future())


class TimingCache:
    """Private, on-disk LRU keyed by task ID and bearer capability digest."""

    def __init__(self, directory: Path, max_bytes: int, *, response_model=TranscriptionResponse,
                 release_id: str | None = RELEASE_ID, namespace: str = "v2",
                 validate: Callable[[TranscriptionResponse], None] | None = None) -> None:
        self.directory = directory
        self.max_bytes = max_bytes
        self.response_model = response_model
        self.release_id = release_id
        self.namespace = namespace
        # Rejects records the current admission policy would not accept from a backend.
        self.validate = validate
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        # The task-only format cannot prove lanes or preprocessing; never migrate it.
        for path in directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{64}\.json", path.name):
                path.unlink(missing_ok=True)
        # One process owns the directory: a .timing-* file is a write interrupted before its
        # rename, invisible to the byte budget and never completed.
        for path in directory.glob(".timing-*"):
            path.unlink(missing_ok=True)
        self._rotate()

    def _path(self, key: tuple[str, str]) -> Path:
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        return self.directory / f"{self.namespace}-{digest}.json"

    def get(self, task_id: str, token: str, input_digest: str | None = None) -> TranscriptionResponse | None:
        key = _timing_key(task_id, token)
        path = self._path(key)
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return None
        try:
            timing = self.response_model.model_validate(record["timing"])
            if (
                record["version"] != 3 or record.get("releaseId") != (self.release_id or timing.models.get("release"))
                or record["taskId"] != task_id or timing.taskId != task_id
                or not isinstance(record["tokenDigest"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["tokenDigest"])
                or not isinstance(record["inputDigest"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["inputDigest"])
            ):
                raise ValueError("invalid timing cache record")
            if self.validate is not None:
                self.validate(timing)
        except (ValueError, KeyError, TypeError, ValidationError):
            path.unlink(missing_ok=True)
            return None
        if not secrets.compare_digest(record["tokenDigest"], key[1]):
            return None
        if input_digest is not None and record["inputDigest"] != input_digest:
            return None
        try:
            os.utime(path)
        except FileNotFoundError:
            return None
        return timing.model_copy(update={"accessToken": token})

    def put(self, timing: TranscriptionResponse, token: str, input_digest: str) -> None:
        key = _timing_key(timing.taskId, token)
        data = json.dumps({
            "version": 3,
            "releaseId": self.release_id or timing.models.get("release"),
            "taskId": timing.taskId,
            "tokenDigest": key[1],
            "inputDigest": input_digest,
            "timing": timing.model_dump(exclude={"accessToken"}),
        }, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(data) > self.max_bytes:
            raise ValueError("timing response exceeds cache limit")
        with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".timing-", delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                temporary.write(data)
                temporary.flush()
                os.fsync(temporary.fileno())
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise
        try:
            target = self._path(key)
            os.replace(temporary_path, target)
            self._rotate(keep=target)
        finally:
            temporary_path.unlink(missing_ok=True)

    def exists(self, task_id: str, token: str) -> bool:
        return self._path(_timing_key(task_id, token)).exists()

    def _rotate(self, keep: Path | None = None) -> None:
        # Evict the record just written last: an older record can carry an equal or later
        # mtime (coarse timestamps, clock steps). It fits alone; put() bounds its size.
        entries = sorted(
            ((path, path.stat()) for path in self.directory.glob("*.json") if path.is_file()),
            key=lambda entry: (entry[0] == keep, entry[1].st_mtime_ns),
        )
        total = sum(stat.st_size for _, stat in entries)
        for path, stat in entries:
            if total <= self.max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= stat.st_size


@dataclass
class Worker:
    token: str
    last_seen: float
    job_id: str | None = None
    operations: tuple[str, ...] = ("transcribe", "draft")
    enhancement_model: EnhancementModel | None = None
    max_lease_bytes: int = DEFAULT_LEASE_BYTES
    client_id: str | None = None
    last_poll: float | None = None
    throughput: dict[str, float] = field(default_factory=dict)
    e2e_model: E2EModel | LegacyE2EModel | None = None
    # What a denoise record follows across re-registration: the public address the proxy reports; where
    # there is none (the address is the proxy's own) the client instance, else this registration alone.
    # A client id by itself is no proof: every volunteer sees the ids of the owners it works for.
    identity: str = field(default_factory=lambda: f"worker:{uuid.uuid4()}")

    def accepts(self, job: Job) -> bool:
        return job.operation in self.operations and (
            job.operation not in E2E_OPERATIONS or e2e_serves(self.e2e_model, job.operation, job.payload.e2eModel)
        ) and (
            job.operation != "enhance" or (
                # Same model id (its graph is pinned by the schema); sha256 hashes client source
                # and changes with unrelated edits, so it must not split requesters from volunteers.
                self.enhancement_model is not None and self.enhancement_model.id == job.payload.model.id
                and (not self.client_id or self.client_id != job.payload.clientId)
            )
        ) and job.lease_response_bytes <= self.max_lease_bytes


@dataclass(frozen=True)
class Failure:
    """A volunteer that failed a lease of a job, and when (monotonic)."""
    worker_id: str
    identity: str
    at: float


@dataclass
class Standing:
    """One volunteer identity's denoise record: failures in a row on work another volunteer then completed."""
    strikes: int = 0
    bans: int = 0
    banned_until: float = 0.0
    # Monotonic time of its last completed denoise job; failures before it no longer count.
    succeeded: float = float("-inf")
    updated: float = 0.0


@dataclass
class Job:
    request_id: str
    operation: Literal["draft", "transcribe", "enhance", "e2e-transcribe", "e2e-draft"]
    payload: DraftPayload | EnhancementPayload | E2EPayload
    raw_payload: str = ""
    paths: dict[str, Path] = field(default_factory=dict)
    # Upload filenames/content types; tracks without an entry use the path name and audio/wav.
    filenames: dict[str, str] = field(default_factory=dict)
    types: dict[str, str] = field(default_factory=dict)
    result: asyncio.Future[DraftResponse | TranscriptionResponse | EnhancementResult | None] = field(
        default_factory=lambda: asyncio.get_running_loop().create_future())
    timing: TranscriptionResponse | None = None
    leased: asyncio.Event = field(default_factory=asyncio.Event)
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    worker_id: str | None = None
    lease_token: str | None = None
    lease_deadline: float | None = None
    lease_started: float | None = None
    backend_url: str | None = None
    phase: Literal["queued", "running"] = "queued"
    owner_digest: str | None = None
    progress: EnhancementProgress | E2EProgress | None = None
    # The current lessee's own progress chain; ``progress`` is what the owner sees and never moves backwards.
    lease_progress: EnhancementProgress | None = None
    # Monotonic time of the lessee's last request or audio transfer.
    lease_seen: float | None = None
    failures: list[Failure] = field(default_factory=list)
    output_paths: dict[str, Path] = field(default_factory=dict)
    io_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    io_task: asyncio.Task | None = None

    def filename(self, field_name: str) -> str:
        return self.filenames.get(field_name, self.paths[field_name].name)

    def upload_files(self, streams: ExitStack) -> dict[str, tuple[str, BinaryIO, str]]:
        """Open every declared track for a multipart forward; ``streams`` owns the handles."""
        return {
            track.fieldName: (self.filename(track.fieldName),
                              streams.enter_context(self.paths[track.fieldName].open("rb")),
                              self.types.get(track.fieldName, "audio/wav"))
            for track in self.payload.tracks
        }

    def draft_request(self) -> dict[str, object]:
        options = self.payload.options
        return {"timing": self.timing.model_dump(exclude={"accessToken"}),
                **({"options": options.model_dump(exclude_none=True)} if options else {})}

    def lease_payload(self, lease_token: str) -> dict[str, object]:
        return {
            "jobId": self.job_id, "leaseToken": lease_token, "operation": self.operation,
            "payload": (
                {"taskId": self.payload.taskId, **self.draft_request()}
                if self.operation == "draft" and self.timing is not None
                else self.payload.model_dump(exclude_none=True)
            ),
            "audio": [
                {"fieldName": track.fieldName,
                 "url": f"/v1/jobs/{self.job_id}/audio/{quote(track.fieldName, safe='')}"}
                for track in self.payload.tracks
            ] if self.operation in ("transcribe", "enhance", "e2e-transcribe")
            or (self.operation == "e2e-draft" and self.paths) else [],
        }

    @cached_property
    def lease_response_bytes(self) -> int:
        # token_urlsafe(32) is 43 ASCII bytes. Use the actual UTF-8 JSON encoding,
        # including options/envelope, before assigning a worker that must read it.
        return len(JSONResponse(self.lease_payload("")).body) + 43

    @cached_property
    def work_units(self) -> float:
        if self.operation == "e2e-draft":
            return float(sum(len(track["tokens"]) for track in self.payload.timing["tracks"]))
        if self.operation == "draft":
            return float(sum(len(track.tokens) for track in self.timing.tracks)) if self.timing else 0.0
        if self.operation == "enhance":
            return sum(track.frameCount / track.sampleRate for track in self.payload.tracks)
        seconds = 0.0
        for path in self.paths.values():
            with wave.open(str(path), "rb") as audio:
                seconds += audio.getnframes() / audio.getframerate()
        return seconds


class Coordinator:
    def __init__(self, settings: CoordinatorSettings, client: httpx.AsyncClient) -> None:
        self.settings = settings
        self.client = client
        self.cache = TimingCache(settings.cache_dir, settings.cache_max_bytes,
                                 validate=validate_punctuated_timing if settings.require_current_release else None)
        self.timing_flights: dict[tuple[str, str], TimingFlight] = {}
        self.workers: dict[str, Worker] = {}
        self.jobs: dict[str, Job] = {}
        self.by_request_id: dict[str, Job] = {}
        self.waiting: deque[str] = deque()
        self.completed: OrderedDict[str, tuple[float, str | None]] = OrderedDict()
        self.inflight = 0
        self.backend_throughput: dict[str, dict[str, float]] = {}
        self.standings: dict[str, Standing] = {}

    def prune(self) -> None:
        now = time.monotonic()
        for worker_id, worker in tuple(self.workers.items()):
            if worker.job_id is None and now - worker.last_seen > self.settings.worker_idle_seconds:
                del self.workers[worker_id]
        while self.completed:
            _, (expiry, _) = next(iter(self.completed.items()))
            if expiry > now and len(self.completed) <= 1024:
                break
            self.completed.popitem(last=False)
        for identity, standing in tuple(self.standings.items()):
            # Bounded memory: a record untouched for a day after any ban ended is forgotten.
            if now - max(standing.updated, standing.banned_until) > BAN_MAX_SECONDS:
                del self.standings[identity]

    def idle_capacity(self, job: Job | None = None) -> bool:
        self.prune()
        idle = sum(
            worker.job_id is None and (worker.accepts(job) if job else
                                      bool(set(worker.operations) & {"transcribe", "draft"}))
            for worker in self.workers.values()
        )
        waiting = sum(
            queued_id in self.jobs and self.jobs[queued_id].operation != "enhance"
            for queued_id in self.waiting
        )
        return idle > waiting

    def banned(self, worker: Worker) -> bool:
        standing = self.standings.get(worker.identity)
        return standing is not None and standing.banned_until > time.monotonic()

    def eligible(self, worker_id: str, worker: Worker, job: Job) -> bool:
        """Whether this volunteer may lease the job: capable of it and, for denoising, neither banned
        nor one that already failed this job (under this registration or an earlier one)."""
        if not worker.accepts(job):
            return False
        return job.operation != "enhance" or not (self.banned(worker) or any(
            failure.worker_id == worker_id or failure.identity == worker.identity for failure in job.failures
        ))

    def volunteer_at_hand(self, job: Job) -> bool:
        """Whether a volunteer that may lease the job is busy with other work or polled moments ago."""
        now = time.monotonic()
        return any(
            self.eligible(worker_id, worker, job) and (
                worker.job_id is not None
                or (worker.last_poll is not None and now - worker.last_poll <= VOLUNTEER_AT_HAND_SECONDS)
            )
            for worker_id, worker in self.workers.items()
        )

    def prefers_other_worker(self, worker: Worker, job: Job, now: float) -> bool:
        current = worker.throughput.get(job.operation, 0.0)
        return any(
            candidate is not worker
            and candidate.job_id is None
            and candidate.last_poll is not None
            and now - candidate.last_poll <= RECENT_WORKER_POLL_SECONDS
            and candidate.throughput.get(job.operation, 0.0) > current
            and self.eligible(candidate_id, candidate, job)
            for candidate_id, candidate in self.workers.items()
        )

    @staticmethod
    def record_throughput(scores: dict[str, float], job: Job, elapsed: float) -> None:
        if elapsed <= 0 or job.work_units <= 0:
            return
        rate = job.work_units / elapsed
        if not math.isfinite(rate):
            return
        previous = scores.get(job.operation)
        scores[job.operation] = rate if previous is None else 0.75 * previous + 0.25 * rate

    def succeed(self, job: Job, result: DraftResponse | TranscriptionResponse | EnhancementResult) -> None:
        worker = self.workers.get(job.worker_id or "")
        if worker is not None and job.lease_started is not None:
            self.record_throughput(worker.throughput, job, time.perf_counter() - job.lease_started)
        if worker is not None and job.operation == "enhance":
            # One completed denoise job clears a volunteer's record; its earlier failures stop counting.
            now = time.monotonic()
            self.standings[worker.identity] = Standing(succeeded=now, updated=now)
        self.release(job)
        if not job.result.done():
            job.result.set_result(result)

    def ordered_backends(self, operation: str, urls: tuple[str, ...]) -> list[str]:
        return sorted(urls, key=lambda base: self.backend_throughput.get(base, {}).get(operation, 0.0),
                      reverse=True)

    def official_deadline(self, owner_deadline: float) -> float:
        reserve = min(self.settings.queue_seconds + self.settings.lease_seconds, _remaining(owner_deadline) / 2)
        return owner_deadline - reserve

    def record_backend_success(self, job: Job, base: str, elapsed: float) -> None:
        self.record_throughput(self.backend_throughput.setdefault(base, {}), job, elapsed)

    def admit(self, *, retry_after: bool = True) -> None:
        """Take one in-flight request slot; the caller must decrement ``inflight`` when done."""
        if self.inflight >= self.settings.max_inflight_requests:
            raise HTTPException(429, "too many in-flight requests",
                                headers={"Retry-After": "5"} if retry_after else None)
        self.inflight += 1

    def enqueue(self, job: Job) -> None:
        self.prune()
        if job.request_id in self.by_request_id or job.request_id in self.completed:
            raise HTTPException(409, "request ID is already registered")
        self.jobs[job.job_id] = job
        self.by_request_id[job.request_id] = job
        job.phase = "running"

    def queue_for_swarm(self, job: Job) -> None:
        job.backend_url = None
        job.phase = "queued"
        self.waiting.append(job.job_id)

    async def swarm_result(self, job: Job, deadline: float) -> object:
        """Queue for volunteers and await the outcome (None on failure); asyncio.TimeoutError
        when no volunteer leases within queue_seconds or the lease/request deadline passes."""
        self.queue_for_swarm(job)
        await asyncio.wait_for(job.leased.wait(), timeout=min(self.settings.queue_seconds, _remaining(deadline)))
        remaining = min(_remaining(job.lease_deadline or 0), _remaining(deadline))
        return await asyncio.wait_for(asyncio.shield(job.result), timeout=remaining)

    async def enhancement_result(self, job: Job, deadline: float) -> EnhancementResult | None:
        """Queue a denoise job for volunteers until one completes it. A volunteer that reports an error,
        uploads a bad result or goes silent loses the lease and the job moves to another volunteer, at most
        ENHANCE_ATTEMPTS per request. None when the job ran out of volunteers; asyncio.TimeoutError when
        nobody leases in time or the lease/request deadline passes."""
        for _ in range(ENHANCE_ATTEMPTS):
            failures = len(job.failures)
            self.queue_for_swarm(job)
            await self.until_leased(job, deadline)
            result = await self.until_settled(job, deadline)
            if isinstance(result, EnhancementResult):
                self.blame(job)
                return result
            # Only a volunteer's own failure moves the job on, and only while it is still the owner's
            # and another volunteer is at hand to take it.
            if len(job.failures) == failures or self.jobs.get(job.job_id) is not job \
                    or not self.volunteer_at_hand(job):
                return None
            job.result, job.leased = asyncio.get_running_loop().create_future(), asyncio.Event()
            job.lease_progress = None
        return None

    async def until_leased(self, job: Job, deadline: float) -> None:
        """Wait for a volunteer to lease the job: queue_seconds, then up to enhance_queue_seconds for as
        long as a volunteer that may take it is at hand (busy with other work, or between polls)."""
        queued = time.monotonic()
        while not job.leased.is_set():
            waited = time.monotonic() - queued
            if waited < self.settings.queue_seconds:
                pause = self.settings.queue_seconds - waited
            elif waited < self.settings.enhance_queue_seconds and self.volunteer_at_hand(job):
                pause = min(self.settings.enhance_queue_seconds - waited, QUEUE_RECHECK_SECONDS)
            else:
                raise asyncio.TimeoutError
            if _remaining(deadline) <= 0:
                raise asyncio.TimeoutError
            try:
                # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow the owner's cancellation.
                async with asyncio.timeout(min(pause, _remaining(deadline))):
                    await job.leased.wait()
            except asyncio.TimeoutError:
                pass

    async def until_settled(self, job: Job, deadline: float) -> object:
        """The lessee's result, or None once it failed or stayed silent for lease_silence_seconds;
        asyncio.TimeoutError at the lease or request deadline."""
        while not job.result.done():
            now = time.monotonic()
            limit = min(job.lease_deadline or 0.0, deadline) - now
            if limit <= 0:
                raise asyncio.TimeoutError
            quiet = (job.lease_seen or now) + self.settings.lease_silence_seconds - now
            if quiet <= 0:
                self.fault(job, job.lease_token, f"silent for {self.settings.lease_silence_seconds:g} s")
                break
            try:
                async with asyncio.timeout(min(limit, quiet)):
                    await asyncio.shield(job.result)
            except asyncio.TimeoutError:
                pass
        return job.result.result() if job.result.done() else None

    def blame(self, job: Job) -> None:
        """Another volunteer completed the job, so its earlier failures were the volunteers' fault, not the
        job's: each identity that failed it since its own last completed job takes one strike, and
        BAN_STRIKES in a row ban it from denoising for ban_seconds, doubled on each repeat until one of
        its jobs succeeds."""
        now = time.monotonic()
        for identity, failed in {failure.identity: failure.at for failure in job.failures}.items():
            standing = self.standings.setdefault(identity, Standing())
            if failed <= standing.succeeded:
                continue  # it completed a job since, or it is the volunteer that completed this one
            standing.strikes += 1
            standing.updated = now
            if standing.strikes >= BAN_STRIKES:
                standing.strikes = BAN_STRIKES - 1
                standing.bans += 1
                seconds = min(self.settings.ban_seconds * 2 ** (standing.bans - 1), BAN_MAX_SECONDS)
                standing.banned_until = now + seconds
                log.warning("denoise volunteer %s banned for %.0f s: it keeps failing jobs other volunteers complete",
                            identity, seconds)

    def release(self, job: Job) -> None:
        worker = self.workers.get(job.worker_id or "")
        if worker is not None and worker.job_id == job.job_id:
            worker.last_seen = time.monotonic()
            worker.job_id = None
        job.worker_id = None
        job.lease_token = None
        job.lease_deadline = None
        job.lease_started = None

    def fail(self, job: Job) -> None:
        self.release(job)
        if not job.result.done():
            job.result.set_result(None)
        job.leased.set()  # Wake queued enhancement on cancellation/failure too.

    def holds(self, job: Job, lease_token: str | None) -> bool:
        """Whether ``lease_token`` is still the job's lease."""
        return (job.lease_token is not None and lease_token is not None
                and secrets.compare_digest(job.lease_token, lease_token))

    def fault(self, job: Job, lease_token: str | None, reason: str) -> bool:
        """The lessee failed this lease (error, bad result or silence): record who and why, then fail the
        attempt. False, and nothing changes, when ``lease_token`` is no longer the job's lease."""
        if not self.holds(job, lease_token):
            return False
        worker_id = job.worker_id or ""
        worker = self.workers.get(worker_id)
        identity = worker.identity if worker is not None else f"worker:{worker_id}"
        job.failures.append(Failure(worker_id, identity, time.monotonic()))
        log.warning("volunteer %s failed %s job %s: %s", identity, job.operation, job.job_id,
                    " ".join(reason[:1000].split())[:300])
        transfer = job.io_task
        self.fail(job)
        if transfer is not None and transfer is not asyncio.current_task():
            # Its download or upload, moving or stalled, must not keep the audio from the next volunteer.
            transfer.cancel()
        return True

    def finish(self, job: Job, *, completed: bool) -> None:
        self.release(job)
        self.jobs.pop(job.job_id, None)
        self.by_request_id.pop(job.request_id, None)
        try:
            self.waiting.remove(job.job_id)
        except ValueError:
            pass
        if completed:
            self.completed[job.request_id] = (time.monotonic() + 45, job.owner_digest)
        self.prune()

    def retire(self, job: Job, *, completed: bool) -> None:
        """End an owner request that held audio: fail any open lease and cancel lease I/O.

        Callers then take ``job.io_lock`` before deleting the job's audio."""
        if self.jobs.get(job.job_id) is job:
            self.fail(job)
            self.finish(job, completed=completed)
        if job.io_task is not None:
            # A stalled volunteer upload/download must not hold the owner's admission or audio.
            job.io_task.cancel()

    def authenticate(self, worker_id: str, token: str) -> Worker:
        worker = self.workers.get(worker_id)
        if worker is None or not secrets.compare_digest(worker.token, token):
            raise HTTPException(401, "worker credentials are invalid")
        return worker

    def status(self, request_id: str, token: str | None = None) -> dict[str, object] | None:
        self.prune()
        job = self.by_request_id.get(request_id)
        owner_digest = job.owner_digest if job else self.completed.get(request_id, (0, None))[1]
        if owner_digest is not None and (
            token is None or not secrets.compare_digest(owner_digest, _token_digest(token))
        ):
            raise HTTPException(404, "request ID not found")
        if job is not None:
            position = 0
            if job.phase == "queued":
                try:
                    position = self.waiting.index(job.job_id) + 1
                except ValueError:
                    pass
            return {"requestId": request_id, "status": job.phase,
                    "position": position, "queuedCount": len(self.waiting),
                    **({"progress": job.progress.model_dump()} if job.progress is not None else {})}
        if request_id in self.completed:
            return {"requestId": request_id, "status": "completed", "position": 0,
                    "queuedCount": len(self.waiting)}
        return None


def _validated_result(job: Job, value: dict[str, object], require_current_release: bool) -> DraftResponse | TranscriptionResponse:
    if job.operation in E2E_OPERATIONS:
        return validate_e2e_result(job, value)
    json.dumps(value, allow_nan=False)
    if job.operation == "draft":
        result = DraftResponse.model_validate(value)
        if require_current_release and result.models.get("release") != RELEASE_ID:
            raise ValueError("draft result belongs to an outdated release")
        result.validate_rows({track.lane for track in job.payload.tracks})
        return result
    result = TranscriptionResponse.model_validate(value)
    if require_current_release:
        validate_punctuated_timing(result)
    if result.taskId != job.payload.taskId or [track.lane for track in result.tracks] != [
        track.lane for track in job.payload.tracks
    ]:
        raise ValueError("transcription taskId and track lanes must match the request")
    if any(
        track.sampleRate != segment.sampleRate
        for track in result.tracks for segment in track.segments
    ):
        raise ValueError("segment sample rate must match its track")
    segment_ids = [segment.id for track in result.tracks for segment in track.segments]
    if len(segment_ids) != len(set(segment_ids)):
        raise ValueError("segment IDs must be unique")
    return result


def _retryable(status_code: int) -> bool:
    return status_code >= 500 or status_code in (408, 429)


async def _backend_request(
    coordinator: Coordinator, job: Job, deadline: float
) -> DraftResponse | TranscriptionResponse | Response:
    """Return the first valid trusted result, else the final upstream (or synthesized) failure."""
    last_failure: Response = JSONResponse({"detail": "trusted inference backends are unavailable"}, status_code=503)
    backends = coordinator.ordered_backends(job.operation, coordinator.settings.backend_urls)
    for index, base in enumerate(backends):
        remaining = (deadline - time.monotonic()) / (len(backends) - index)
        if remaining <= 0:
            break
        timeout = min(coordinator.settings.backend_timeout_seconds, remaining)
        job.backend_url = base
        started = time.perf_counter()
        try:
            with ExitStack() as streams:
                body = ({"json": job.draft_request()} if job.operation == "draft" else
                        {"data": {"payload": job.raw_payload}, "files": job.upload_files(streams)})
                upstream = await asyncio.wait_for(coordinator.client.post(
                    f"{base}/v1/{job.operation}", **body,
                    headers={**BACKEND_HEADERS, "X-Babel-Request-Id": job.request_id},
                    timeout=httpx.Timeout(timeout, connect=min(5.0, timeout)),
                ), timeout=timeout)
        except (httpx.TransportError, asyncio.TimeoutError):
            continue
        if _retryable(upstream.status_code):
            last_failure = Response(upstream.content, status_code=upstream.status_code,
                                    media_type=upstream.headers.get("content-type"))
            continue
        if upstream.status_code == 200:
            try:
                result = _validated_result(job, upstream.json(), coordinator.settings.require_current_release)
            except (ValueError, ValidationError, TypeError):
                last_failure = JSONResponse({"detail": "trusted inference result is invalid"}, status_code=502)
                continue
            coordinator.record_backend_success(job, base, time.perf_counter() - started)
            return result
        headers = {"Retry-After": upstream.headers["retry-after"]} if "retry-after" in upstream.headers else {}
        return Response(upstream.content, status_code=upstream.status_code,
                        headers=headers, media_type=upstream.headers.get("content-type"))
    return last_failure


async def _receive_official_enhancement(
    response: httpx.Response, job: Job, settings: CoordinatorSettings
) -> EnhancementResult:
    payload = job.payload
    content_type = response.headers.get("content-type", "")
    if not re.match(r"^multipart/form-data(?:;|$)", content_type, re.IGNORECASE):
        raise ValueError("official enhancement did not return multipart audio")
    maximum = sum(44 + track.frameCount * 2 for track in payload.tracks) + PAYLOAD_BYTES
    declared = response.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > maximum):
        raise ValueError("official enhancement response exceeds the lanes' size")
    stream = response.aiter_bytes(CHUNK_BYTES).__aiter__()
    received = 0

    async def receive() -> Message:
        nonlocal received
        try:
            chunk = await anext(stream)
        except StopAsyncIteration:
            if declared is not None and received != int(declared):
                raise ValueError("official enhancement response length mismatch")
            return {"type": "http.request", "body": b"", "more_body": False}
        received += len(chunk)
        if received > maximum:
            raise ValueError("official enhancement response exceeds the lanes' size")
        return {"type": "http.request", "body": chunk, "more_body": True}

    incoming = Request({"type": "http", "method": "POST", "path": "/",
                        "headers": [(b"content-type", content_type.encode("latin-1"))]}, receive)
    form = await read_enhancement_multipart(incoming)
    try:
        items = list(form.multi_items())
        fields = dict(items)
        if len(items) != len(payload.tracks) + 1 or set(fields) != {"result", *(track.fieldName for track in payload.tracks)}:
            raise ValueError("official enhancement returned unexpected or duplicate fields")
        text = fields["result"]
        if not isinstance(text, str) or len(text.encode("utf-8")) > PAYLOAD_BYTES:
            raise ValueError("official enhancement metadata exceeds its bound")
        report = json.loads(text)
        if (not isinstance(report, dict)
                or set(report) != {"ok", "provider", "taskId", "model", "modelSha256", "tracks"}
                or report["ok"] is not True or report["provider"] != "swarm"
                or report["taskId"] != payload.taskId):
            raise ValueError("official enhancement returned a different owner request")
        result = EnhancementResult.model_validate({
            key: report[key] for key in ("model", "modelSha256", "tracks")
        })
        result.validate_request(payload)
        parent = next(iter(job.paths.values())).parent
        with tempfile.TemporaryDirectory(prefix="official-", dir=parent) as temporary:
            paths: dict[str, Path] = {}
            for index, (track, metadata) in enumerate(zip(payload.tracks, result.tracks, strict=True)):
                upload = fields[track.fieldName]
                if not isinstance(upload, UploadFile):
                    raise ValueError("official enhancement omitted binary audio")
                path = Path(temporary) / f"enhanced-{index}.wav"
                await copy_enhancement_audio(
                    upload, path, metadata, max_bytes=settings.max_track_bytes,
                    max_seconds=settings.max_audio_seconds, output=True,
                )
                paths[track.fieldName] = path
            # Publish paths only after every returned identity, digest and clock validates.
            completed = {}
            for index, (name, path) in enumerate(paths.items()):
                target = parent / f"enhanced-{index}.wav"
                path.replace(target)
                completed[name] = target
            job.output_paths = completed
        return result
    finally:
        await form.close()


async def _official_enhancement_request(
    coordinator: Coordinator, job: Job, deadline: float
) -> EnhancementResult | None:
    backends = coordinator.ordered_backends("enhance", coordinator.settings.backend_urls)
    for index, base in enumerate(backends):
        now = time.monotonic()
        remaining = min(coordinator.settings.backend_timeout_seconds,
                        (deadline - now) / (len(backends) - index))
        attempt_deadline = now + remaining
        if remaining <= 0:
            break
        try:
            # Older official ASR-only services are not enhancement-capable. Do not
            # upload recordings until the exact GPU model is advertised as ready.
            health = await asyncio.wait_for(
                coordinator.client.get(f"{base}/health", headers=RELEASE_HEADERS, timeout=min(5.0, remaining)),
                timeout=min(5.0, remaining),
            )
            if not health.is_success:
                continue
            report = health.json()
            capability = report.get("enhancement") if isinstance(report, dict) else None
            if (not isinstance(report, dict) or report.get("ok") is not True
                    or report.get("release") != RELEASE_ID or not isinstance(capability, dict)
                    or capability.get("provider") != "webgpu"
                    or capability.get("id") != job.payload.model.id):
                continue
        except (httpx.TransportError, asyncio.TimeoutError, ValueError):
            continue
        remaining = attempt_deadline - time.monotonic()
        if remaining <= 0:
            continue
        job.backend_url = base
        started = time.perf_counter()
        try:
            async with asyncio.timeout(remaining):
                with ExitStack() as streams:
                    async with coordinator.client.stream(
                        "POST", f"{base}/v1/enhance", files=job.upload_files(streams),
                        data={"payload": job.payload.model_dump_json(exclude_none=True)},
                        headers={**BACKEND_HEADERS, "X-Babel-Request-Id": job.request_id},
                        timeout=httpx.Timeout(remaining, connect=min(5.0, remaining)),
                    ) as response:
                        if response.status_code >= 500 or response.status_code in (404, 408, 409, 426, 429):
                            continue
                        if response.status_code != 200:
                            raise HTTPException(response.status_code, "Official enhancement rejected the request.")
                        try:
                            result = await _receive_official_enhancement(response, job, coordinator.settings)
                        except (HTTPException, ValueError, TypeError, ValidationError):
                            continue
                        coordinator.record_backend_success(job, base, time.perf_counter() - started)
                        return result
        except (httpx.TransportError, asyncio.TimeoutError):
            continue
    job.backend_url = None
    return None


def create_app(settings: CoordinatorSettings | None = None, client: httpx.AsyncClient | None = None) -> FastAPI:
    resolved = settings or CoordinatorSettings.from_env()
    owned_client = client is None
    transport = client or httpx.AsyncClient(trust_env=False)
    state = Coordinator(resolved, transport)

    @asynccontextmanager
    async def lifespan(_service: FastAPI):
        try:
            yield
        finally:
            if owned_client:
                await transport.aclose()
    service = FastAPI(title="Babel L0 Inference Coordinator", version="1.0.0", lifespan=lifespan)
    service.add_middleware(WorkerBodyLimitMiddleware, max_bytes=resolved.max_request_bytes)
    service.add_middleware(InferenceReleaseMiddleware, enforced=resolved.require_current_release)
    service.add_middleware(
        CORSMiddleware,
        allow_origin_regex=ALLOWED_ORIGIN_RE,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Babel-Local-Engine", "X-Babel-Request-Id", "X-Babel-E2E-Release", "X-Babel-Remote-Key", RELEASE_HEADER],
        expose_headers=["Retry-After"],
        max_age=600,
    )
    service.state.coordinator = state
    mount_e2e_routes(service, state, resolved, transport)

    @service.get("/v1/inference-release")
    async def inference_release():
        return {**RELEASE, "enforced": resolved.require_current_release}


    @service.get("/health")
    async def health() -> dict[str, object]:
        state.prune()
        swarm = {"workers": len(state.workers), "jobs": len(state.jobs),
                 "queued": len(state.waiting)}
        for base in resolved.backend_urls:
            try:
                upstream = await transport.get(f"{base}/health", timeout=2.0)
                if upstream.is_success:
                    report = upstream.json()
                    if isinstance(report, dict) and report.get("ok") is True:
                        if resolved.require_current_release and report.get("release") != RELEASE_ID:
                            continue
                        return {**report, "swarm": swarm}
            except (httpx.TransportError, ValueError):
                continue
        return {"ok": state.idle_capacity(), "service": "coordinator",
                "swarm": swarm, "backendsAvailable": False}

    @service.get("/v1/queue/{request_id}")
    async def queue_status(request_id: str, request: Request) -> dict[str, object]:
        token = _access_token(request, required=False)
        status = state.status(request_id, token)
        if status is None and request.headers.get("authorization") is not None:
            # Private enhancement polling must not leak an unknown owner request to ASR backends.
            raise HTTPException(404, "request ID not found")
        job = state.by_request_id.get(request_id)
        candidates = [(job.backend_url, 5.0)] if job is not None and job.backend_url is not None else []
        if status is None:
            candidates += [(base, 2.0) for base in resolved.backend_urls]
        for base, timeout in candidates:
            try:
                upstream = await transport.get(f"{base}/v1/queue/{quote(request_id, safe='')}",
                                               timeout=timeout, headers=BACKEND_HEADERS)
                if upstream.is_success:
                    return upstream.json()
            except (httpx.TransportError, ValueError):
                continue
        if status is None:
            raise HTTPException(404, "request ID not found")
        return status

    @service.post("/v1/workers/register")
    async def register(body: RegisterBody, request: Request) -> dict[str, str]:
        operations, e2e_model = tuple(body.operations), body.e2eModel
        if isinstance(e2e_model, LegacyE2EModel):
            if e2e_model == resolved.e2e_legacy_model:
                # The configured legacy release times for clients that negotiate it; CTC-text drafting never.
                operations = tuple(op for op in operations if op != "e2e-draft")
            else:
                # Other CTC-text donors keep their other operations; they never time or draft.
                operations, e2e_model = tuple(op for op in operations if op not in E2E_OPERATIONS), None
                if not operations:
                    raise HTTPException(426, "this Gold version's shared E2E model is retired; update Gold Drafting to volunteer")
        elif e2e_model is not None and (resolved.e2e_model is None or e2e_model not in (
                resolved.e2e_model, resolved.e2e_model.timing())):
            raise HTTPException(426, "coordinator is not configured for this L0 replacement model")
        state.prune()
        if len(state.workers) >= resolved.max_workers:
            raise HTTPException(503, "coordinator worker registry is full", headers={"Retry-After": "5"})
        worker_id = str(uuid.uuid4())
        token = secrets.token_urlsafe(32)
        address = _public_address(request)
        state.workers[worker_id] = Worker(
            token, time.monotonic(), operations=operations,
            enhancement_model=body.enhancementModel,
            max_lease_bytes=body.maxLeaseBytes,
            client_id=body.clientId,
            e2e_model=e2e_model,
            identity=(f"ip:{address}" if address else f"client:{body.clientId}" if body.clientId
                      else f"worker:{worker_id}"),
        )
        return {"workerId": worker_id, "token": token}

    @service.post("/v1/workers/lease", response_model=None)
    async def lease(body: WorkerBody) -> Response | dict[str, object]:
        worker = state.authenticate(body.workerId, body.token)
        worker.last_seen = time.monotonic()
        worker.last_poll = worker.last_seen
        if worker.job_id is not None:
            return Response(status_code=204)
        for job_id in tuple(state.waiting):
            job = state.jobs.get(job_id)
            if job is None or job.result.done():
                state.waiting.remove(job_id)
                continue
            if not state.eligible(body.workerId, worker, job) or state.prefers_other_worker(worker, job, worker.last_seen):
                continue
            state.waiting.remove(job_id)
            worker.job_id = job.job_id
            job.worker_id = body.workerId
            job.lease_token = secrets.token_urlsafe(32)
            job.lease_deadline = time.monotonic() + resolved.lease_seconds
            job.lease_started = time.perf_counter()
            job.lease_seen = worker.last_seen
            job.phase = "running"
            job.leased.set()
            return JSONResponse(job.lease_payload(job.lease_token))
        return Response(status_code=204)

    def authorized_job(job_id: str, lease_token: str) -> Job:
        job = state.jobs.get(job_id)
        if job is None or job.worker_id is None or job.lease_token is None:
            raise HTTPException(404, "job lease not found")
        if not secrets.compare_digest(job.lease_token, lease_token):
            raise HTTPException(403, "invalid lease token")
        if job.lease_deadline is None or time.monotonic() >= job.lease_deadline:
            state.fail(job)
            raise HTTPException(404, "job lease expired")
        job.lease_seen = time.monotonic()
        return job

    @asynccontextmanager
    async def lease_io(job: Job, lease_token: str):
        """Serialize lease-checked audio transfer with owner cleanup, which cancels ``io_task``."""
        async with job.io_lock:
            authorized_job(job.job_id, lease_token)
            job.io_task = asyncio.current_task()
            try:
                yield
            finally:
                job.io_task = None

    class LockedAudioResponse(FileResponse):
        def __init__(self, job: Job, lease_token: str, field_name: str) -> None:
            super().__init__(job.paths[field_name], media_type="audio/wav", filename=job.filename(field_name),
                             headers={"Cache-Control": "no-store"})
            self.job, self.lease_token = job, lease_token

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            async def sending(message: Message) -> None:
                await send(message)
                if self.job.lease_token == self.lease_token:
                    self.job.lease_seen = time.monotonic()  # a download that still moves is not silence

            # Cleanup must not remove an input while a worker download holds it open.
            async with lease_io(self.job, self.lease_token):
                await super().__call__(scope, receive, sending)

    def lease_bearer(request: Request) -> str:
        authorization = request.headers.get("authorization", "")
        if not authorization.startswith("Bearer "):
            raise HTTPException(401, "lease bearer token is required")
        return authorization[7:]

    @service.get("/v1/jobs/{job_id}/audio/{field_name}")
    async def job_audio(job_id: str, field_name: str, request: Request) -> FileResponse:
        lease_token = lease_bearer(request)
        job = authorized_job(job_id, lease_token)
        if field_name not in job.paths:
            raise HTTPException(404, "audio field not found")
        if job.operation in ("enhance", "e2e-transcribe", "e2e-draft"):
            return LockedAudioResponse(job, lease_token, field_name)
        return FileResponse(job.paths[field_name], media_type="audio/wav", filename=job.filename(field_name))

    def worker_job(job_id: str, body: LeaseBody) -> Job:
        state.authenticate(body.workerId, body.token)
        job = authorized_job(job_id, body.leaseToken)
        if job.worker_id != body.workerId:
            raise HTTPException(403, "lease belongs to another worker")
        return job

    @service.post("/v1/jobs/{job_id}/progress")
    async def progress(job_id: str, body: ProgressBody) -> dict[str, bool]:
        job = worker_job(job_id, body)
        if job.operation in E2E_OPERATIONS:
            if not isinstance(body.progress, E2EProgress):
                raise HTTPException(422, "shared E2E progress has the wrong schema")
            if body.progress.lane is not None and body.progress.lane not in {track.lane for track in job.payload.tracks}:
                raise HTTPException(422, "shared E2E progress belongs to a different lane")
            previous = job.progress
            if isinstance(previous, E2EProgress) and (
                previous.phase, previous.model, previous.lane, previous.total
            ) == (body.progress.phase, body.progress.model, body.progress.lane, body.progress.total) and body.progress.completed < previous.completed:
                raise HTTPException(422, "shared E2E progress regressed")
            job.progress = body.progress
            return {"ok": True}
        if job.operation != "enhance":
            raise HTTPException(422, "only enhancement jobs publish this progress")
        if not isinstance(body.progress, EnhancementProgress):
            raise HTTPException(422, "enhancement progress has the wrong schema")
        try:
            body.progress.validate_update(job.payload, job.lease_progress)
        except ValueError as exc:
            raise HTTPException(422, "invalid or regressing enhancement progress") from exc
        job.lease_progress = body.progress
        # The owner's client rejects progress that moves backwards, and a volunteer that takes a job over
        # starts again: the owner keeps the furthest point until the new volunteer passes it.
        if not isinstance(job.progress, EnhancementProgress) or not _behind(body.progress, job.progress):
            job.progress = body.progress
        return {"ok": True}

    @service.post("/v1/jobs/{job_id}/complete")
    async def complete(job_id: str, request: Request) -> dict[str, bool]:
        if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            lease_token = lease_bearer(request)
            job = authorized_job(job_id, lease_token)
            if job.operation != "enhance":
                raise HTTPException(422, "multipart completion is only for enhancement")
            check_content_length(request, resolved.max_request_bytes)
            # Serialize result writers with downloads and cancellation cleanup.
            async with lease_io(job, lease_token):
                try:
                    async def receiving() -> Message:
                        message = await request.receive()
                        if job.lease_token == lease_token:
                            job.lease_seen = time.monotonic()  # an upload that still moves is not silence
                        return message

                    form = await read_enhancement_multipart(Request(request.scope, receiving))
                    try:
                        body, files = parse_enhancement_multipart(form, EnhancementCompleteBody)
                        worker_job(job_id, body)
                        body.result.validate_request(job.payload)
                        # Each lease writes its own files (an earlier lease, or an official attempt that
                        # timed out while publishing, may have left some behind); only a completed
                        # lease's files become the job's result.
                        outputs: dict[str, Path] = {}
                        for index, (track, metadata) in enumerate(zip(
                            job.payload.tracks, body.result.tracks, strict=True
                        )):
                            path = job.paths[track.fieldName].parent / f"enhanced-{index}-{len(job.failures)}.wav"
                            await copy_enhancement_audio(
                                files[track.fieldName], path, metadata,
                                max_bytes=resolved.max_track_bytes,
                                max_seconds=resolved.max_audio_seconds, output=True,
                            )
                            outputs[track.fieldName] = path
                        # The owner may have disconnected or the lease expired during upload.
                        worker_job(job_id, body)
                        job.output_paths = outputs
                        state.succeed(job, body.result)
                    finally:
                        await form.close()
                except HTTPException as exc:
                    if exc.status_code not in (401, 403, 404):
                        state.fault(job, lease_token, f"completion refused: HTTP {exc.status_code} {exc.detail}")
                    raise
                except (ValueError, ValidationError) as exc:
                    state.fault(job, lease_token, "result does not match the request")
                    raise HTTPException(422, "worker result does not match the request") from exc
                except OSError:
                    # The coordinator's own disk, not the volunteer: this attempt fails with nobody on record.
                    if state.holds(job, lease_token):
                        state.fail(job)
                    raise
                except BaseException:
                    # Also reached when this upload is cancelled after the job moved on: a lease that is
                    # no longer the job's must not fail the next volunteer's attempt.
                    state.fault(job, lease_token, "completion upload did not finish")
                    raise
            return {"ok": True}
        check_content_length(request, WORKER_BODY_BYTES)
        try:
            body = CompleteBody.model_validate(await request.json())
        except (ValueError, ValidationError) as exc:
            raise HTTPException(422, "invalid worker completion") from exc
        job = worker_job(job_id, body)
        if body.error is not None:
            state.fault(job, body.leaseToken, f"volunteer error: {body.error}")
            return {"ok": True}
        if job.operation == "enhance":
            state.fault(job, body.leaseToken, "completion without WAVs")
            raise HTTPException(422, "enhancement requires multipart WAV completion")
        try:
            result = _validated_result(job, body.result, resolved.require_current_release)
        except (ValidationError, ValueError) as exc:
            state.fault(job, body.leaseToken, "result does not match the request")
            raise HTTPException(422, "worker result does not match the request") from exc
        state.succeed(job, result)
        return {"ok": True}

    async def run_enhancement(job: Job, deadline: float) -> EnhancementResult:
        result = await _official_enhancement_request(state, job, state.official_deadline(deadline))
        if result is not None:
            return result
        try:
            result = await state.enhancement_result(job, deadline)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                503, "No matching WebGPU volunteer completed enhancement in time. Originals are unchanged; try again later.",
            ) from exc
        if not isinstance(result, EnhancementResult):
            raise HTTPException(503, "The WebGPU volunteer could not enhance these lanes. Originals are unchanged.")
        return result

    @service.post("/v1/enhance")
    async def enhance(request: Request) -> Response:
        require_local_proxy(request)
        token = _access_token(request)
        if len(token) != 43:
            raise HTTPException(401, "enhancement requires a 32-byte owner bearer capability")
        request_id = request.headers.get("x-babel-request-id", "")
        try:
            if str(uuid.UUID(request_id)) != request_id:
                raise ValueError("noncanonical UUID")
        except ValueError as exc:
            raise HTTPException(400, "enhancement requires a UUID X-Babel-Request-Id") from exc
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise HTTPException(415, "enhancement requires multipart originals")
        check_content_length(request, resolved.max_request_bytes)
        state.admit()
        temporary = None
        job = None
        cleaned = False
        response_owns_cleanup = False

        async def cleanup(completed: bool = False) -> None:
            nonlocal cleaned
            if cleaned:
                return
            cleaned = True
            try:
                if job is not None:
                    state.retire(job, completed=completed)
                if temporary is not None:
                    if job is None:
                        temporary.cleanup()
                    else:
                        async with job.io_lock:
                            temporary.cleanup()
            finally:
                state.inflight -= 1

        deadline = time.monotonic() + resolved.request_timeout_seconds
        async def prepare_response() -> Response:
            nonlocal temporary, job
            temporary = tempfile.TemporaryDirectory(prefix="babel-enhancement-")
            form = await read_enhancement_multipart(request)
            try:
                payload, files = parse_enhancement_multipart(form, EnhancementPayload)
                paths = {}
                for index, track in enumerate(payload.tracks):
                    path = Path(temporary.name) / f"original-{index}.wav"
                    await copy_enhancement_audio(
                        files[track.fieldName], path, track,
                        max_bytes=resolved.max_track_bytes, max_seconds=resolved.max_audio_seconds,
                    )
                    paths[track.fieldName] = path
                job = Job(request_id, "enhance", payload, paths=paths, owner_digest=_token_digest(token))
            finally:
                await form.close()
            state.enqueue(job)
            result = await until_disconnect(request, run_enhancement(job, deadline), "enhancement owner disconnected")
            return EnhancementResponse(payload, result, job.output_paths, cleanup)

        try:
            response = await asyncio.wait_for(prepare_response(), timeout=resolved.request_timeout_seconds)
            response_owns_cleanup = True
            return response
        except asyncio.TimeoutError as exc:
            raise HTTPException(503, "Enhancement request timed out. Originals are unchanged.") from exc
        finally:
            if not response_owns_cleanup:
                await cleanup()

    async def run_job(job: Job, deadline: float) -> Response | DraftResponse | TranscriptionResponse:
        state.enqueue(job)
        completed = False
        try:
            outcome = await _backend_request(state, job, state.official_deadline(deadline))
            if isinstance(outcome, Response) and _retryable(outcome.status_code) and state.idle_capacity(job):
                try:
                    result = await state.swarm_result(job, deadline)
                except asyncio.TimeoutError:
                    result = None
                if result is not None:
                    outcome = result
            completed = True
            return outcome
        finally:
            state.finish(job, completed=completed)

    async def flight_result(flight: TimingFlight, token: str, deadline: float) -> TranscriptionResponse | None:
        try:
            result = await asyncio.wait_for(asyncio.shield(flight.result), timeout=_remaining(deadline))
        except asyncio.TimeoutError as exc:
            raise HTTPException(503, "timing request timed out") from exc
        return result.model_copy(update={"accessToken": token}) if result else None

    async def cached_timing(task_id: str, token: str, deadline: float) -> TranscriptionResponse | None:
        cached = state.cache.get(task_id, token)
        if cached is not None:
            return cached
        flight = state.timing_flights.get(_timing_key(task_id, token))
        return None if flight is None else await flight_result(flight, token, deadline)

    @service.post("/v1/timing/lookup", response_model=TranscriptionResponse)
    async def lookup(request: Request, body: TaskBody) -> TranscriptionResponse:
        token = _access_token(request, required=False)
        deadline = time.monotonic() + resolved.request_timeout_seconds
        timing = await cached_timing(body.taskId, token, deadline) if token else None
        if timing is None:
            raise HTTPException(404, "timing not found")
        return timing

    @service.post("/v1/draft", response_model=DraftResponse)
    async def draft(request: Request, body: TaskBody) -> Response | DraftResponse:
        token = _access_token(request, required=False)
        if token is None:
            raise HTTPException(404, "timing not found")
        request_id = parse_request_id(request)
        state.admit()
        deadline = time.monotonic() + resolved.request_timeout_seconds
        try:
            timing = await cached_timing(body.taskId, token, deadline)
            if timing is None:
                raise HTTPException(404, "timing not found")
            if time.monotonic() >= deadline:
                raise HTTPException(503, "draft request timed out")
            try:
                payload = DraftPayload(
                    taskId=timing.taskId,
                    tracks=[
                        {"lane": track.lane, "fieldName": f"audio:{index}"}
                        for index, track in enumerate(timing.tracks)
                    ],
                    options=body.options,
                )
            except ValidationError as exc:
                raise HTTPException(422, exc.errors(include_context=False, include_input=False)) from exc
            return await run_job(Job(request_id, "draft", payload, timing=timing), deadline)
        finally:
            state.inflight -= 1

    @service.post("/v1/transcribe", response_model=TranscriptionResponse)
    async def transcribe(request: Request) -> Response | TranscriptionResponse:
        require_local_proxy(request)
        token = _access_token(request)
        request_id = parse_request_id(request)
        check_content_length(request, resolved.max_request_bytes)
        state.admit()
        deadline = time.monotonic() + resolved.request_timeout_seconds
        uploads: list[UploadFile] = []
        try:
            form = await read_form(request)
            uploads = [value for _, value in form.multi_items() if isinstance(value, UploadFile)]
            payload, raw_payload, files = parse_draft_form(form)
            with tempfile.TemporaryDirectory(prefix="babel-coordinator-") as temporary:
                paths: dict[str, Path] = {}
                filenames: dict[str, str] = {}
                types: dict[str, str] = {}
                audio_digests: list[str] = []
                for index, track in enumerate(payload.tracks):
                    upload = files[track.fieldName]
                    path = Path(temporary) / f"track-{index}.wav"
                    audio_digests.append(await copy_wav_upload(
                        upload, path, resolved.max_track_bytes, resolved.max_audio_seconds
                    ))
                    await upload.close()
                    uploads.remove(upload)
                    paths[track.fieldName] = path
                    filenames[track.fieldName] = upload.filename or f"track-{index}.wav"
                    types[track.fieldName] = upload.content_type or "audio/wav"
                identity = _timing_input_digest(payload, tuple(audio_digests))
                cached = state.cache.get(payload.taskId, token, identity)
                if cached is not None:
                    return cached
                if state.cache.exists(payload.taskId, token):
                    raise HTTPException(409, "task ID already belongs to different transcription input")
                key = _timing_key(payload.taskId, token)
                flight = state.timing_flights.get(key)
                if flight is not None:
                    if flight.input_digest != identity:
                        raise HTTPException(409, "task ID already belongs to different transcription input")
                    result = await flight_result(flight, token, deadline)
                    if result is None:
                        raise HTTPException(503, "timing request failed")
                    return result
                flight = TimingFlight(identity)
                state.timing_flights[key] = flight
                try:
                    response = await run_job(Job(request_id, "transcribe", payload, raw_payload,
                                                 paths, filenames, types), deadline)
                    if isinstance(response, Response):
                        return response
                    try:
                        state.cache.put(response, token, identity)
                    except ValueError as exc:
                        raise HTTPException(503, "timing result exceeds cache capacity") from exc
                    flight.result.set_result(response)
                    return response.model_copy(update={"accessToken": token})
                finally:
                    if not flight.result.done():
                        flight.result.set_result(None)
                    state.timing_flights.pop(key, None)
        finally:
            try:
                await asyncio.gather(*(upload.close() for upload in uploads), return_exceptions=True)
            finally:
                state.inflight -= 1

    return service


app = create_app()
