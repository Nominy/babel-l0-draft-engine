"""Shared-E2E donor contract and official-first routing, separate from legacy L0 semantics."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Literal

import httpx
from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import UploadFile
from starlette.responses import JSONResponse

from .schemas import (DraftOptions, DraftPayload, DraftResponse, DraftRow, TrackSpec,
                      TranscriptionResponse, TranscriptionTrack)

PROTOCOL = "babel-shared-e2e-webgpu-v1"
OPERATIONS = frozenset(("e2e-transcribe", "e2e-draft"))
SHA = r"^[a-f0-9]{64}$"


class E2EModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    protocol: Literal["babel-shared-e2e-webgpu-v1"]
    release: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
    checkpointSha256: str = Field(pattern=SHA)
    graphSha256: str = Field(pattern=SHA)
    sidecarSha256: str = Field(pattern=SHA)
    frontendSha256: str = Field(pattern=SHA)
    segmentationSha256: str = Field(pattern=SHA)
    decoderSha256: str = Field(pattern=SHA)

    def capability(self) -> dict:
        return {"ready": True, "protocol": self.protocol, "release": self.release,
                "provider": "webgpu", "audio": "original", "neuralCpuFallback": False,
                "llm": False, "e2e": self.model_dump(exclude={"protocol", "release", "decoderSha256"}),
                "resources": {"e2e/decoder.json": self.decoderSha256}}

    def matches_report(self, report: object) -> bool:
        if (not isinstance(report, dict) or report.get("ready") is not True
                or report.get("neuralCpuFallback") is not False or report.get("llm") is not False
                or ("privateValidation" in report and report["privateValidation"] is not False)):
            return False
        expected = self.capability()
        if any(report.get(key) != expected[key] for key in
               ("protocol", "release", "provider", "audio")):
            return False
        model, resources = report.get("e2e"), report.get("resources")
        return (isinstance(model, dict) and isinstance(resources, dict)
                and all(model.get(k) == v for k, v in expected["e2e"].items())
                and resources.get("e2e/decoder.json") == self.decoderSha256)


class E2EUpload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    taskId: str = Field(min_length=1, max_length=256)
    tracks: list[TrackSpec] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def identity(self):
        DraftPayload.valid_task_id(self.taskId)
        if (len({t.lane for t in self.tracks}) != len(self.tracks)
                or len({t.fieldName for t in self.tracks}) != len(self.tracks)
                or any(t.fieldName not in ("audio:1", "audio:2") for t in self.tracks)):
            raise ValueError("shared E2E requires distinct original lanes and audio fields")
        return self


class E2ETrackSpec(TrackSpec):
    sourceSha256: str = Field(pattern=SHA)
    bytes: int = Field(ge=44, le=240 * 1024 * 1024, strict=True)


class E2EPayload(E2EUpload):
    e2eModel: E2EModel
    tracks: list[E2ETrackSpec] = Field(min_length=1, max_length=2)
    timing: dict | None = None
    options: DraftOptions | None = None


class E2ETrack(TranscriptionTrack):
    e2e: dict


class E2ETiming(TranscriptionResponse):
    tracks: list[E2ETrack] = Field(min_length=1, max_length=2)


class E2EDraft(DraftResponse):
    rows: list[DraftRow] = Field(default_factory=list)


class E2EProgress(BaseModel):
    model_config = ConfigDict(extra="forbid")
    phase: str = Field(min_length=1, max_length=80)
    completed: int = Field(ge=0, le=1_000_000_000, strict=True)
    total: int = Field(ge=0, le=1_000_000_000, strict=True)
    lane: str | None = Field(default=None, max_length=128)
    model: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def counts(self):
        if self.total and self.completed > self.total:
            raise ValueError("progress exceeds its total")
        return self


class E2ETaskBody(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    taskId: str = Field(min_length=1, max_length=256)
    options: DraftOptions | None = None


def validate_result(job, value: dict) -> E2ETiming | E2EDraft:
    json.dumps(value, allow_nan=False)
    model = job.payload.e2eModel
    result = E2ETiming.model_validate(value) if job.operation == "e2e-transcribe" else E2EDraft.model_validate(value)
    execution, e2e = result.models.get("execution"), result.models.get("e2e")
    if (result.models.get("release") != model.release or not isinstance(execution, dict)
            or execution.get("provider") != "webgpu" or execution.get("observedNeuralCpuFallback") is not False
            or not isinstance(e2e, dict) or e2e.get("audio") != "original" or e2e.get("llm") is not False):
        raise ValueError("shared E2E result has incompatible execution evidence")
    executed_model = execution.get("model")
    if not isinstance(executed_model, dict) or any(executed_model.get(key) != getattr(model, key) for key in
            ("checkpointSha256", "graphSha256", "sidecarSha256", "frontendSha256", "segmentationSha256")):
        raise ValueError("shared E2E model identity differs")
    lanes = [track.lane for track in job.payload.tracks]
    if isinstance(result, E2ETiming):
        if result.taskId != job.payload.taskId or [track.lane for track in result.tracks] != lanes:
            raise ValueError("shared E2E task/lane ownership differs")
        ids = set()
        for track in result.tracks:
            record = track.e2e
            if (record.get("releaseId") != model.release or record.get("graphSha256") != model.graphSha256
                    or record.get("decodeConfigSha256") != model.decoderSha256
                    or record.get("pipeline") != "shared-encoder-learned-rows-v1"
                    or not isinstance(record.get("segments"), list)
                    or len(record["segments"]) != len(track.segments)):
                raise ValueError("shared E2E decode record differs")
            previous = 0
            for segment in track.segments:
                if segment.sampleRate != track.sampleRate or segment.startSample < previous or segment.id in ids:
                    raise ValueError("invalid shared E2E segment clock or identity")
                ids.add(segment.id)
                previous = segment.endSample
        # Preserve declared Original identities for subsequent donor rendering, never the owner's bearer.
        result.accessToken = None
        result.models = {**result.models, "swarmInput": [track.model_dump() for track in job.payload.tracks]}
    else:
        if result.summary.get("taskId") != job.payload.taskId or len({row.id for row in result.rows}) != len(result.rows):
            raise ValueError("shared E2E draft ownership differs")
        if any(row.lane not in lanes or not math.isfinite(row.startSeconds) or not math.isfinite(row.endSeconds)
               or row.startSeconds < 0 for row in result.rows):
            raise ValueError("shared E2E draft clock or lane differs")
        preserved = job.payload.options.preserveRows if job.payload.options else None
        if preserved is not None:
            expected = {row.rowId: row for row in preserved}
            if len(result.rows) != len(expected) or any(row.id not in expected or
                    (row.lane, row.startSeconds, row.endSeconds) !=
                    (expected[row.id].speakerKey, expected[row.id].startSeconds, expected[row.id].endSeconds)
                    for row in result.rows):
                raise ValueError("shared E2E draft changed preserved rows")
    return result


def mount_routes(service, state, settings, transport):
    # Imported after coordinator classes exist; the replacement uses the same lease registry.
    from .coordinator import Job, TimingCache, _access_token, _request_id, _copy_audio, _check_length, WORKER_BODY_BYTES

    cache = TimingCache(settings.cache_dir, settings.cache_max_bytes,
                        response_model=E2ETiming, release_id=None, namespace="e2e-v2")
    flights: dict[tuple[str, str], tuple[str, asyncio.Future]] = {}

    def admitted(request: Request, *, discovery=False) -> E2EModel:
        model = settings.e2e_model
        if model is None:
            raise HTTPException(503, "shared E2E is not configured on this coordinator")
        release = request.headers.get("x-babel-e2e-release")
        if (not discovery or release is not None) and release != model.release:
            raise HTTPException(426, "negotiate the current shared E2E release before upload")
        return model

    def headers(model: E2EModel, token: str | None = None, request_id: str | None = None):
        result = {"X-Babel-E2E-Release": model.release}
        if settings.e2e_remote_key:
            result["X-Babel-Remote-Key"] = settings.e2e_remote_key
        if token is not None:
            result["Authorization"] = f"Bearer {token}"
        if request_id is not None:
            result["X-Babel-Request-Id"] = request_id
        return result

    async def compatible_backends(model: E2EModel):
        for base in state.ordered_backends("e2e-transcribe", settings.e2e_backend_urls):
            try:
                response = await transport.get(f"{base}/v1/e2e/capabilities", headers=headers(model), timeout=2.0)
                if response.is_success:
                    report = response.json()
                    if model.matches_report(report):
                        yield base, report
            except (httpx.TransportError, ValueError):
                continue

    @service.get("/v1/e2e/capabilities")
    async def capabilities(request: Request):
        model = admitted(request, discovery=True)
        async for _base, report in compatible_backends(model):
            # Preserve the actual upstream provenance for already-installed clients;
            # do not replace a verified report with fabricated/minimal metadata.
            return report
        state.prune()
        if any(worker.job_id is None and worker.e2e_model == model and OPERATIONS <= set(worker.operations)
               for worker in state.workers.values()):
            return model.capability()
        raise HTTPException(503, "no ready compatible official or swarm L0 replacement is available")

    async def official(job, token: str, deadline: float):
        async for base, _report in compatible_backends(job.payload.e2eModel):
            remaining = min(settings.backend_timeout_seconds, deadline - time.monotonic())
            if remaining <= 0:
                return None
            job.backend_url = base
            started = time.monotonic()
            try:
                async with asyncio.timeout(remaining):
                    if job.operation == "e2e-transcribe":
                        payload = {"taskId": job.payload.taskId, "tracks": [
                            {"lane": track.lane, "fieldName": track.fieldName} for track in job.payload.tracks]}
                        with ExitStack() as streams:
                            files = {track.fieldName: (job.filenames[track.fieldName],
                                     streams.enter_context(job.paths[track.fieldName].open("rb")), "audio/wav")
                                     for track in job.payload.tracks}
                            response = await transport.post(f"{base}/v1/e2e/transcribe", files=files,
                                data={"payload": json.dumps(payload)}, headers=headers(job.payload.e2eModel, token, job.request_id),
                                timeout=remaining)
                    else:
                        response = await transport.post(f"{base}/v1/e2e/draft", json={"taskId": job.payload.taskId,
                            **({"options": job.payload.options.model_dump(exclude_none=True)} if job.payload.options else {})},
                            headers=headers(job.payload.e2eModel, token, job.request_id), timeout=remaining)
                if response.is_success:
                    result = validate_result(job, response.json())
                    state.record_backend_success(job, base, time.monotonic() - started)
                    return result
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except (httpx.TransportError, TimeoutError) as exc:
                # An admitted POST can outlive its connection. Reconcile a completed
                # transcription, but never duplicate uncertain GPU work on a donor.
                if job.operation == "e2e-transcribe":
                    try:
                        lookup = await transport.post(f"{base}/v1/e2e/timing/lookup",
                            json={"taskId": job.payload.taskId}, headers=headers(job.payload.e2eModel, token), timeout=5.0)
                        if lookup.is_success:
                            return validate_result(job, lookup.json())
                    except (httpx.TransportError, ValueError, ValidationError):
                        pass
                raise HTTPException(503, "official L0 outcome is uncertain; no automatic inference replay was made") from exc
            except (ValueError, ValidationError):
                continue
        return None

    async def dispatch(job, token, request):
        deadline = time.monotonic() + settings.request_timeout_seconds
        state.enqueue(job)
        async def execute():
            result = await official(job, token, state.official_deadline(deadline))
            if result is not None:
                return result
            state.queue_for_swarm(job)
            try:
                await asyncio.wait_for(job.leased.wait(), min(settings.queue_seconds, max(0, deadline-time.monotonic())))
                remaining = min(max(0, (job.lease_deadline or 0)-time.monotonic()), max(0, deadline-time.monotonic()))
                result = await asyncio.wait_for(asyncio.shield(job.result), remaining)
            except asyncio.TimeoutError:
                result = None
            if result is None:
                raise HTTPException(503, "no compatible swarm worker completed the L0 replacement request")
            return result
        async def disconnected():
            while (await request.receive())["type"] != "http.disconnect":
                pass
        work, disconnect = asyncio.create_task(execute()), asyncio.create_task(disconnected())
        completed = False
        try:
            done, _ = await asyncio.wait((work, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                raise HTTPException(499, "L0 replacement owner disconnected")
            result = await work
            completed = True
            return result
        finally:
            work.cancel(); disconnect.cancel()
            await asyncio.gather(work, disconnect, return_exceptions=True)
            if not job.result.done():
                state.fail(job)
            state.finish(job, completed=completed)
            if job.io_task is not None:
                job.io_task.cancel()
            async with job.io_lock:
                pass

    @service.get("/v1/e2e/queue/{request_id}")
    async def queue_status(request_id: str, request: Request):
        model = admitted(request)
        token = _access_token(request)
        status = state.status(request_id, token)
        if status is None:
            raise HTTPException(404, "request ID not found")
        job = state.by_request_id.get(request_id)
        if job and job.operation not in OPERATIONS:
            raise HTTPException(404, "request ID not found")
        if job and job.backend_url:
            try:
                response = await transport.get(f"{job.backend_url}/v1/e2e/queue/{request_id}",
                                               headers=headers(model, token), timeout=2.0)
                if response.is_success:
                    return response.json()
            except (httpx.TransportError, ValueError):
                pass
        return status


    def owned_timing(task_id, token, model):
        timing = cache.get(task_id, token)
        if timing is None or timing.models.get("release") != model.release:
            raise HTTPException(404, "shared E2E timing not found; recapture Original audio")
        return timing

    @service.post("/v1/e2e/timing/lookup")
    async def lookup(request: Request, body: E2ETaskBody):
        model = admitted(request)
        return owned_timing(body.taskId, _access_token(request), model).model_dump(exclude_none=True)

    @service.post("/v1/e2e/draft")
    async def draft(request: Request, body: E2ETaskBody):
        model, token = admitted(request), _access_token(request)
        timing = owned_timing(body.taskId, token, model)
        if state.inflight >= settings.max_inflight_requests:
            raise HTTPException(429, "too many in-flight requests")
        if body.options and body.options.preprocessing not in (None, "raw"):
            raise HTTPException(422, "shared E2E only accepts Original audio")
        try:
            tracks = [E2ETrackSpec.model_validate(track) for track in timing.models["swarmInput"]]
            if body.options and body.options.preserveRows:
                rows = body.options.preserveRows
                if len({row.rowId for row in rows}) != len(rows) or any(row.speakerKey not in {t.lane for t in tracks} for row in rows):
                    raise ValueError("invalid preserved row identities")
            payload = E2EPayload(taskId=body.taskId, tracks=tracks, e2eModel=model,
                                 timing=timing.model_dump(exclude={"accessToken"}), options=body.options)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, "invalid shared E2E draft request") from exc
        job = Job(_request_id(request), "e2e-draft", payload, "", {}, {}, {},
                  asyncio.get_running_loop().create_future(), owner_digest=hashlib.sha256(token.encode()).hexdigest())
        state.inflight += 1
        try:
            result = await dispatch(job, token, request)
            return result.model_dump(exclude_none=True)
        finally:
            state.inflight -= 1

    @service.post("/v1/e2e/transcribe")
    async def transcribe(request: Request):
        model, token = admitted(request), _access_token(request)
        request_id = _request_id(request)
        _check_length(request, settings.max_request_bytes)
        if state.inflight >= settings.max_inflight_requests:
            raise HTTPException(429, "too many in-flight requests")
        state.inflight += 1
        try:
            with tempfile.TemporaryDirectory(prefix="babel-shared-e2e-") as directory:
                form = await request.form()
                try:
                    if len(form.getlist("payload")) != 1 or not isinstance(form.get("payload"), str):
                        raise HTTPException(422, "one shared E2E payload is required")
                    try:
                        upload = E2EUpload.model_validate_json(form["payload"])
                    except ValidationError as exc:
                        raise HTTPException(422, "invalid shared E2E upload") from exc
                    fields = [key for key, _ in form.multi_items() if key != "payload"]
                    if len(fields) != len(upload.tracks) or set(fields) != {track.fieldName for track in upload.tracks}:
                        raise HTTPException(422, "exactly the declared Original audio fields are required")
                    paths, tracks = {}, []
                    for index, track in enumerate(upload.tracks):
                        file = form[track.fieldName]
                        if not isinstance(file, UploadFile):
                            raise HTTPException(422, "Original audio must be a file")
                        destination = Path(directory) / f"original-{index}.wav"
                        digest = await _copy_audio(file, destination, settings.max_track_bytes, settings.max_audio_seconds)
                        paths[track.fieldName] = destination
                        tracks.append(E2ETrackSpec(**track.model_dump(), sourceSha256=digest, bytes=destination.stat().st_size))
                finally:
                    await form.close()
                payload = E2EPayload(taskId=upload.taskId, tracks=tracks, e2eModel=model)
                identity = hashlib.sha256(payload.model_dump_json().encode()).hexdigest()
                cached = cache.get(payload.taskId, token, identity)
                if cached is not None and cached.models.get("release") == model.release:
                    return cached.model_dump(exclude_none=True)
                if cache.exists(payload.taskId, token):
                    raise HTTPException(409, "task belongs to different Original input or model")
                key = (payload.taskId, hashlib.sha256(token.encode()).hexdigest())
                if key in flights:
                    existing, future = flights[key]
                    if existing != identity:
                        raise HTTPException(409, "task already has different in-flight Original input")
                    result = await asyncio.wait_for(asyncio.shield(future), settings.request_timeout_seconds)
                    if result is None:
                        raise HTTPException(503, "shared E2E request failed")
                    return result.model_copy(update={"accessToken": token}).model_dump(exclude_none=True)
                future = asyncio.get_running_loop().create_future()
                flights[key] = (identity, future)
                try:
                    job = Job(request_id, "e2e-transcribe", payload, "", paths,
                              {field: path.name for field, path in paths.items()},
                              {field: "audio/wav" for field in paths}, asyncio.get_running_loop().create_future(),
                              owner_digest=key[1])
                    result = await dispatch(job, token, request)
                    cache.put(result, token, identity)
                    future.set_result(result)
                    return result.model_copy(update={"accessToken": token}).model_dump(exclude_none=True)
                finally:
                    if not future.done():
                        future.set_result(None)
                    flights.pop(key, None)
        finally:
            state.inflight -= 1
