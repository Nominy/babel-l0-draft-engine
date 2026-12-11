from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from email import policy
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace
import uuid

import httpx
import pytest
from starlette.requests import Request

from l0_draft_engine import coordinator as coordinator_module
from l0_draft_engine.coordinator import CoordinatorSettings, WorkerBodyLimitMiddleware, create_app
from l0_draft_engine.http_common import BodyTooLarge
from l0_draft_engine.enhancement import MODEL_ID, SOURCE_GRAPH_SHA256, read_multipart
from l0_draft_engine.inference_release import RELEASE_HEADERS, RELEASE_ID


OWNER = "a" * 43
OTHER_OWNER = "b" * 43
MODEL = {"id": MODEL_ID, "sha256": "1" * 64, "sourceGraphSha256": SOURCE_GRAPH_SHA256}
CLIENT_ID = "abcdef01-2345-4678-9abc-def012345678"
OTHER_CLIENT_ID = "12345678-1234-4567-89ab-123456789abc"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def wav(*, floating: bool = False, channels: int = 1, nonfinite: bool = False) -> bytes:
    samples = (struct.pack("<f", float("nan") if nonfinite else 0.125) if floating else b"\x00\x10") * 160 * channels
    width = 4 if floating else 2
    return (b"RIFF" + struct.pack("<I", 36 + len(samples)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 3 if floating else 1, channels, 16_000,
                          16_000 * channels * width, channels * width, width * 8)
            + b"data" + struct.pack("<I", len(samples)) + samples)


def payload(originals: tuple[bytes, bytes] | None = None) -> dict:
    originals = originals or (wav(), wav())
    return {"taskId": "original/task", "model": dict(MODEL), "tracks": [
        {"trackId": f"track-{index}", "speakerKey": f"speaker-{index}", "trackLabel": f"Speaker {index}",
         "fieldName": f"audio:{index}", "sourceSha256": hashlib.sha256(source).hexdigest(),
         "sampleRate": 16_000, "frameCount": 160}
        for index, source in enumerate(originals, 1)
    ]}


def result(body: dict, outputs: tuple[bytes, bytes] | None = None) -> dict:
    outputs = outputs or (wav(), wav())
    return {"model": MODEL_ID, "modelSha256": body["model"]["sha256"], "tracks": [
        {**{key: value for key, value in track.items() if key != "fieldName"},
         "mimeType": "audio/wav", "wavSha256": hashlib.sha256(output).hexdigest(),
         "totalBytes": len(output), "chunkCount": 1}
        for track, output in zip(body["tracks"], outputs, strict=True)
    ]}


def owner_headers(request_id: str, token: str = OWNER) -> dict[str, str]:
    return {**RELEASE_HEADERS, "X-Babel-Local-Engine": "1", "X-Babel-Request-Id": request_id,
            "Authorization": f"Bearer {token}"}


def files(pair: tuple[bytes, bytes] | None = None) -> dict:
    return {f"audio:{index}": (f"{index}.wav", content, "audio/wav")
            for index, content in enumerate(pair or (wav(), wav()), 1)}


def settings(tmp_path: Path, **changes) -> CoordinatorSettings:
    values = dict(backend_urls=("http://asr-only",), cache_dir=tmp_path / "cache",
                  max_track_bytes=4096, max_request_bytes=12_000,
                  queue_seconds=5, lease_seconds=5, request_timeout_seconds=15)
    return CoordinatorSettings(**{**values, **changes})


@asynccontextmanager
async def environment(tmp_path: Path, **changes):
    def forbidden_backend(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "release": RELEASE_ID})
        raise AssertionError(f"enhancement audio must not reach an ASR-only backend: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(forbidden_backend)) as upstream:
        app = create_app(settings(tmp_path, **changes), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            yield app, client


async def register(client: httpx.AsyncClient, *, model: dict | None = MODEL, operations=None,
                   client_id: str | None = None) -> dict:
    body = {"modelBundleSchema": "babel-browser-model-bundle-v3", "modelRelease": RELEASE_ID, "protocolVersion": 3}
    if client_id is not None:
        body["clientId"] = client_id
    if model is not None:
        body.update(enhancementModel=model, operations=operations or ["enhance"])
    elif operations is not None:
        body["operations"] = operations
    response = await client.post("/v1/workers/register", json=body, headers=RELEASE_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


async def submit(client: httpx.AsyncClient, request_id: str, body: dict | None = None,
                 originals: tuple[bytes, bytes] | None = None) -> httpx.Response:
    return await client.post("/v1/enhance", data={"payload": json.dumps(body or payload(originals))},
                             files=files(originals), headers=owner_headers(request_id))


async def admitted(app, client, *, body=None, originals=None):
    request_id = str(uuid.uuid4())
    event = asyncio.Event()
    enqueue = app.state.coordinator.queue_for_swarm

    def notify(job):
        enqueue(job)
        event.set()

    app.state.coordinator.queue_for_swarm = notify
    pending = asyncio.create_task(submit(client, request_id, body, originals))
    try:
        await asyncio.wait_for(event.wait(), timeout=3)
    except BaseException:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        raise
    finally:
        app.state.coordinator.queue_for_swarm = enqueue
    return request_id, pending, app.state.coordinator.by_request_id[request_id]


async def lease(client, worker):
    response = await client.post("/v1/workers/lease", json=worker, headers=RELEASE_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


async def complete(client, worker, leased, body, *, outputs=None, metadata=None, headers=None):
    return await client.post(f"/v1/jobs/{leased['jobId']}/complete", data={"payload": json.dumps({
        **worker, "leaseToken": leased["leaseToken"], "result": metadata or result(body, outputs),
    })}, files=files(outputs), headers=headers or {
        **RELEASE_HEADERS, "Authorization": f"Bearer {leased['leaseToken']}",
    })


def multipart_result(response: httpx.Response) -> dict:
    message = BytesParser(policy=policy.default).parsebytes(
        f"Content-Type: {response.headers['content-type']}\r\nMIME-Version: 1.0\r\n\r\n".encode() + response.content
    )
    return {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
            for part in message.iter_parts()}


def assert_clean(app, job) -> None:
    state = app.state.coordinator
    assert state.inflight == 0 and not state.jobs and not state.by_request_id and not state.waiting
    assert all(worker.job_id is None for worker in state.workers.values())
    assert not any(path.exists() for path in (*job.paths.values(), *job.output_paths.values()))
    assert not list(state.cache.directory.iterdir())


@pytest.mark.anyio
@pytest.mark.parametrize("floating,channels", [(False, 1), (False, 2), (True, 1), (True, 2), (False, 40)])
async def test_round_trip_preserves_originals_and_protects_completed_status(tmp_path, floating, channels):
    original = wav(floating=floating, channels=channels)
    # The last case deliberately exceeds the tiny test limit but remains valid WAV.
    async with environment(tmp_path, max_track_bytes=32_000, max_request_bytes=70_000) as (app, client):
        worker = await register(client)
        body = payload((original, wav()))
        request_id, pending, job = await admitted(app, client, body=body, originals=(original, wav()))
        for token in (None, OTHER_OWNER):
            headers = {**RELEASE_HEADERS, **({"Authorization": f"Bearer {token}"} if token else {})}
            assert (await client.get(f"/v1/queue/{request_id}", headers=headers)).status_code == 404
        status = await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))
        assert status.json() == {"requestId": request_id, "status": "queued", "position": 1, "queuedCount": 1}
        leased = await lease(client, worker)
        assert leased["operation"] == "enhance" and leased["payload"] == body
        for item, expected in zip(leased["audio"], (original, wav()), strict=True):
            assert (await client.get(item["url"])).status_code == 401
            assert (await client.get(item["url"], headers={"Authorization": f"Bearer {OTHER_OWNER}"})).status_code == 403
            downloaded = await client.get(item["url"], headers={"Authorization": f"Bearer {leased['leaseToken']}"})
            assert downloaded.content == expected and downloaded.headers["cache-control"] == "no-store"
        assert (await complete(client, worker, leased, body)).status_code == 200
        response = await pending
        assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
        parts = multipart_result(response)
        assert set(parts) == {"result", "audio:1", "audio:2"}
        assert json.loads(parts["result"]) == {"ok": True, "provider": "swarm", "taskId": body["taskId"], **result(body)}
        assert parts["audio:1"] == parts["audio:2"] == wav()
        assert int(response.headers["content-length"]) == len(response.content)
        assert (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).json()["status"] == "completed"
        assert (await client.get(f"/v1/queue/{request_id}")).status_code == 404
        assert (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id, OTHER_OWNER))).status_code == 404
        assert (await complete(client, worker, leased, body)).status_code == 404
        assert_clean(app, job)

@pytest.mark.anyio
async def test_swarm_only_coordinator_serves_enhancement_from_a_volunteer_and_reports_its_own_health(tmp_path):
    async with environment(tmp_path, backend_urls=()) as (app, client):
        assert CoordinatorSettings(cache_dir=tmp_path / "cache").backend_urls == ()
        health = (await client.get("/health")).json()
        assert health["service"] == "coordinator" and health["backendsAvailable"] is False
        worker = await register(client)
        body = payload()
        _, pending, job = await admitted(app, client, body=body)
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, body)).status_code == 200
        response = await pending
        assert response.status_code == 200
        assert json.loads(multipart_result(response)["result"])["provider"] == "swarm"
        assert_clean(app, job)


def official_response(body, outputs=None, *, wrong_task=False):
    outputs = outputs or (wav(), wav())
    boundary = "official-enhancement-proof"
    metadata = {"ok": True, "provider": "swarm",
                "taskId": "other-task" if wrong_task else body["taskId"], **result(body, outputs)}
    parts = [(f"--{boundary}\r\nContent-Disposition: form-data; name=\"result\"\r\n\r\n".encode()
              + json.dumps(metadata).encode() + b"\r\n")]
    for index, audio in enumerate(outputs, 1):
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"audio:{index}\"; filename=\"{index}.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
                     + audio + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return httpx.Response(200, content=b"".join(parts),
                          headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})


@pytest.mark.anyio
async def test_official_enhancement_has_priority_over_idle_swarm_and_cleans_outputs(tmp_path, monkeypatch):
    clock = [time.monotonic()]
    monkeypatch.setattr(coordinator_module, "time",
                        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=lambda: clock[0]))
    entered, finish = asyncio.Event(), asyncio.Event()
    body = payload()
    changed = bytearray(wav())
    changed[-2:] = b"\x00\x08"
    outputs = (bytes(changed), wav())

    async def backend(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "release": RELEASE_ID,
                                             "enhancement": {**MODEL, "provider": "webgpu"}})
        assert request.url.path == "/v1/enhance"
        entered.set()
        await finish.wait()
        clock[0] += 1.0
        return official_response(body, outputs)

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(settings(tmp_path), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            worker = await register(client)
            request_id = str(uuid.uuid4())
            pending = asyncio.create_task(submit(client, request_id, body))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                job = app.state.coordinator.by_request_id[request_id]
                assert not app.state.coordinator.waiting
                assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
                assert job.backend_url == "http://asr-only"
                finish.set()
                response = await asyncio.wait_for(pending, 3)
                assert response.status_code == 200
                parts = multipart_result(response)
                assert parts["audio:1"] == outputs[0] != wav()
                assert app.state.coordinator.backend_throughput["http://asr-only"]["enhance"] > 0
                assert_clean(app, job)
            finally:
                finish.set()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["unavailable", "other-model", "wrong-task", "corrupt-wave", "stall"])
async def test_official_failure_enables_swarm_only_after_validation_fails(tmp_path, failure):
    calls = []
    body = payload()

    async def backend(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            model = {**MODEL, **({"id": "zipenhancer-webgpu-other"} if failure == "other-model" else {})}
            return httpx.Response(200, json={"ok": True, "release": RELEASE_ID,
                                             "enhancement": {**model, "provider": "webgpu"}})
        assert request.url.path == "/v1/enhance"
        if failure == "unavailable":
            return httpx.Response(503)
        if failure == "stall":
            await asyncio.Event().wait()
        response = official_response(body, wrong_task=failure == "wrong-task")
        if failure == "corrupt-wave":
            response = httpx.Response(200, content=response.content.replace(wav(), wav()[:-2] + b"\x00\x09", 1),
                                      headers={"Content-Type": response.headers["content-type"]})
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(settings(tmp_path, queue_seconds=0.2, lease_seconds=0.3,
                                  request_timeout_seconds=1.2), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            worker = await register(client)
            _, pending, job = await admitted(app, client, body=body)
            assert calls == (["/health"] if failure == "other-model" else ["/health", "/v1/enhance"])
            assert not app.state.coordinator.backend_throughput
            leased = await lease(client, worker)
            assert (await complete(client, worker, leased, body)).status_code == 200
            assert (await pending).status_code == 200
            assert_clean(app, job)


@pytest.mark.anyio
async def test_official_backend_with_another_build_of_the_same_model_serves_enhancement(tmp_path):
    # The descriptor sha256 hashes client source; another build of the same model id is compatible.
    body = payload()
    calls = []

    async def backend(request):
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "release": RELEASE_ID,
                                             "enhancement": {**MODEL, "sha256": "2" * 64, "provider": "webgpu"}})
        return official_response(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(settings(tmp_path), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            response = await submit(client, str(uuid.uuid4()), body)
            assert response.status_code == 200, response.text
            assert calls == ["/health", "/v1/enhance"]
            assert not app.state.coordinator.jobs


@pytest.mark.anyio
@pytest.mark.parametrize("stall_phase", ["health", "enhance"])
async def test_stalled_official_leaves_time_for_next_enhancement_official(tmp_path, stall_phase):
    body = payload()
    attempts = []
    changed = wav()[:-2] + b"\x00\x08"

    async def backend(request):
        attempts.append((request.url.host, request.url.path))
        if request.url.host == "stalled" and (
                stall_phase == "health" or request.url.path == "/v1/enhance"):
            await asyncio.Event().wait()
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "release": RELEASE_ID,
                                             "enhancement": {**MODEL, "provider": "webgpu"}})
        return official_response(body, (changed, changed))

    config = settings(tmp_path, backend_urls=("http://stalled", "http://healthy"),
                      queue_seconds=0.2, lease_seconds=0.3, request_timeout_seconds=1.2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(config, client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            await register(client)
            response = await submit(client, str(uuid.uuid4()), body)
            assert response.status_code == 200, response.text
            parts = multipart_result(response)
            assert parts["audio:1"] == parts["audio:2"] == changed
            assert attempts == [
                ("stalled", "/health"),
                *([("stalled", "/v1/enhance")] if stall_phase == "enhance" else []),
                ("healthy", "/health"), ("healthy", "/v1/enhance"),
            ]


@pytest.mark.anyio
async def test_model_capability_not_build_hash_and_busy_matching_worker_receive_queued_jobs(tmp_path):
    async with environment(tmp_path) as (app, client):
        old = await register(client, model=None)
        other_build = await register(client, model={**MODEL, "sha256": "2" * 64})
        matching = await register(client)
        first_id, first, first_job = await admitted(app, client)
        second_id, second, second_job = await admitted(app, client)
        assert (await client.post("/v1/workers/lease", json=old)).status_code == 204, "no model, no lease"
        first_lease = await lease(client, other_build)
        assert first_lease["jobId"] == first_job.job_id, "another build of the same model id is compatible"
        second_lease = await lease(client, matching)
        assert second_lease["jobId"] == second_job.job_id
        assert (await client.post("/v1/workers/lease", json=matching)).status_code == 204, "busy workers lease nothing"
        assert (await complete(client, other_build, first_lease, payload())).status_code == 200
        assert (await first).status_code == 200
        assert (await complete(client, matching, second_lease, payload())).status_code == 200
        assert (await second).status_code == 200
        assert_clean(app, second_job)


@pytest.mark.anyio
@pytest.mark.parametrize("worker_client_id", [CLIENT_ID, CLIENT_ID.upper()])
async def test_own_worker_cannot_lease_enhancement_but_other_matching_worker_can(tmp_path, worker_client_id):
    async with environment(tmp_path) as (app, client):
        own = await register(client, client_id=worker_client_id)
        other = await register(client, client_id=OTHER_CLIENT_ID)
        body = {**payload(), "clientId": CLIENT_ID}
        _, pending, job = await admitted(app, client, body=body)
        assert app.state.coordinator.workers[own["workerId"]].client_id == CLIENT_ID
        assert (await client.post("/v1/workers/lease", json=own)).status_code == 204
        assert job.worker_id is None and job.job_id in app.state.coordinator.waiting
        leased = await lease(client, other)
        assert leased["jobId"] == job.job_id and leased["payload"] == body
        assert (await complete(client, other, leased, body)).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("worker_client_id,payload_client_id", [
    (None, None), (CLIENT_ID, None), (None, CLIENT_ID),
])
async def test_omitted_client_ids_preserve_enhancement_eligibility(tmp_path, worker_client_id, payload_client_id):
    async with environment(tmp_path) as (app, client):
        worker = await register(client, client_id=worker_client_id)
        body = payload()
        if payload_client_id is not None:
            body["clientId"] = payload_client_id
        _, pending, job = await admitted(app, client, body=body)
        leased = await lease(client, worker)
        assert leased["payload"] == body
        assert (await complete(client, worker, leased, body)).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("client_id", [
    "", "not-a-uuid", CLIENT_ID.replace("-", ""), f" {CLIENT_ID}", f"{CLIENT_ID}\n",
    CLIENT_ID[:-1] + "g", 123, True, [], {},
])
async def test_invalid_client_ids_rejected_for_registration_and_enhancement(tmp_path, client_id):
    async with environment(tmp_path) as (app, client):
        response = await client.post("/v1/workers/register", json={
            "modelBundleSchema": "babel-browser-model-bundle-v3", "protocolVersion": 3,
            "modelRelease": RELEASE_ID, "clientId": client_id,
        })
        assert response.status_code == 422
        assert not app.state.coordinator.workers
        response = await submit(client, str(uuid.uuid4()), {**payload(), "clientId": client_id})
        assert response.status_code == 422
        assert app.state.coordinator.inflight == 0 and not app.state.coordinator.jobs


@pytest.mark.parametrize("operation", ["transcribe", "draft"])
def test_client_id_does_not_exclude_asr_or_draft(operation):
    worker = coordinator_module.Worker("token", time.monotonic(), client_id=CLIENT_ID)
    job = coordinator_module.Job(
        request_id="request", operation=operation,
        payload=coordinator_module.DraftPayload.model_validate({
            "taskId": "task", "tracks": [
                {"lane": "speaker-1", "fieldName": "audio:1"},
                {"lane": "speaker-2", "fieldName": "audio:2"},
            ],
        }),
        raw_payload="", paths={}, filenames={}, types={}, result=None,
    )
    assert worker.accepts(job)


@pytest.mark.anyio
@pytest.mark.parametrize("candidate_state", [
    "fast", "stale", "never-polled", "busy", "own-client", "other-build", "small-lease",
    "different-operation", "unknown", "equal",
])
async def test_measured_fast_worker_preference_is_compatible_and_bounded(tmp_path, candidate_state):
    async with environment(tmp_path) as (app, client):
        current = await register(client)
        faster = await register(client, client_id=CLIENT_ID if candidate_state == "own-client" else OTHER_CLIENT_ID)
        assert (await client.post("/v1/workers/lease", json=faster)).status_code == 204
        body = {**payload(), "clientId": CLIENT_ID}
        _, pending, job = await admitted(app, client, body=body)
        state = app.state.coordinator
        current_worker = state.workers[current["workerId"]]
        candidate = state.workers[faster["workerId"]]
        state.record_throughput(current_worker.throughput, job, 2.0)
        state.record_throughput(candidate.throughput, job, 1.0)
        if candidate_state == "stale":
            candidate.last_poll -= coordinator_module.RECENT_WORKER_POLL_SECONDS + 1
        elif candidate_state == "never-polled":
            candidate.last_poll = None
        elif candidate_state == "busy":
            candidate.job_id = "other-job"
        elif candidate_state == "other-build":
            # Another build of the same model id is a compatible volunteer, not a different model.
            candidate.enhancement_model = candidate.enhancement_model.model_copy(update={"sha256": "2" * 64})
        elif candidate_state == "small-lease":
            candidate.max_lease_bytes = job.lease_response_bytes - 1
        elif candidate_state == "different-operation":
            candidate.throughput = {"transcribe": 100.0}
        elif candidate_state == "unknown":
            candidate.throughput.clear()
            current_worker.throughput.clear()
        elif candidate_state == "equal":
            candidate.throughput = dict(current_worker.throughput)
        selected = current
        if candidate_state in ("fast", "other-build"):
            assert (await client.post("/v1/workers/lease", json=current)).status_code == 204
            selected = faster
        leased = await lease(client, selected)
        assert (await complete(client, selected, leased, body)).status_code == 200
        assert (await pending).status_code == 200
        candidate.job_id = None
        assert_clean(app, job)


@pytest.mark.anyio
async def test_throughput_ewma_and_official_order_are_per_operation(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        _, pending, job = await admitted(app, client)
        state = app.state.coordinator
        assert job.work_units == pytest.approx(0.02)
        scores = {}
        state.record_throughput(scores, job, 2.0)
        assert scores == {"enhance": pytest.approx(0.01)}
        state.record_throughput(scores, job, 1.0)
        assert scores == {"enhance": pytest.approx(0.0125)}
        state.record_throughput(scores, job, 0.0)
        assert scores == {"enhance": pytest.approx(0.0125)}
        urls = ("http://first", "http://second")
        assert state.ordered_backends("enhance", urls) == list(urls)
        state.record_backend_success(job, urls[0], 2.0)
        state.record_backend_success(job, urls[1], 1.0)
        assert state.ordered_backends("enhance", urls) == list(reversed(urls))
        assert state.ordered_backends("transcribe", urls) == list(urls)
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert state.workers[worker["workerId"]].throughput["enhance"] > 0
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_fast_lease_records_throughput_with_a_coarse_monotonic_clock(tmp_path, monkeypatch):
    # Windows time.monotonic() advances in ~15.6 ms ticks; a fast lease must not measure 0 s.
    frozen = time.monotonic()
    monkeypatch.setattr(coordinator_module, "time",
                        SimpleNamespace(monotonic=lambda: frozen, perf_counter=time.perf_counter))
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert app.state.coordinator.workers[worker["workerId"]].throughput["enhance"] > 0
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("changes", [
    {"operations": ["enhance"]}, {"operations": []}, {"operations": ["enhance", "enhance"], "enhancementModel": MODEL},
    {"operations": ["draft"], "enhancementModel": MODEL},
    {"operations": ["enhance"], "enhancementModel": {**MODEL, "sourceGraphSha256": "0" * 64}},
    {"operations": ["enhance"], "enhancementModel": {**MODEL, "id": "other-model"}},
    {"operations": ["enhance"], "enhancementModel": {**MODEL, "sha256": "F" * 64}},
])
async def test_registration_rejects_inconsistent_or_unpinned_capabilities(tmp_path, changes):
    async with environment(tmp_path) as (_, client):
        response = await client.post("/v1/workers/register", json={
            "modelBundleSchema": "babel-browser-model-bundle-v3", "protocolVersion": 3,
            "modelRelease": RELEASE_ID, **changes,
        })
        assert response.status_code == 422


@pytest.mark.anyio
async def test_no_matching_worker_is_bounded_without_any_asr_fallback(tmp_path):
    async with environment(tmp_path, queue_seconds=0.01) as (app, client):
        await register(client, model=None)
        await register(client, model={**MODEL, "sha256": "2" * 64})
        response = await asyncio.wait_for(submit(client, str(uuid.uuid4())), timeout=2)
        assert response.status_code == 503 and "Originals are unchanged" in response.text
        assert app.state.coordinator.inflight == 0 and not app.state.coordinator.jobs
        assert not list(app.state.coordinator.cache.directory.iterdir())


@pytest.mark.anyio
@pytest.mark.parametrize("reason", ["expiry", "cancel", "worker-error"])
async def test_lease_expiry_cancel_and_worker_error_cleanup_without_fallback(tmp_path, reason):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        request_id, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        if reason == "expiry":
            job.lease_deadline = time.monotonic() - 1
            assert (await client.get(leased["audio"][0]["url"], headers={
                "Authorization": f"Bearer {leased['leaseToken']}"
            })).status_code == 404
        elif reason == "cancel":
            pending.cancel()
        else:
            assert (await client.post(f"/v1/jobs/{job.job_id}/complete", json={
                **worker, "leaseToken": leased["leaseToken"], "error": "GPU unavailable",
            })).status_code == 200
        if reason == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            assert (await pending).status_code == 503
        assert (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).status_code == 404
        assert (await complete(client, worker, leased, payload())).status_code == 404
        assert_clean(app, job)


@pytest.mark.anyio
async def test_progress_requires_lease_owner_and_rejects_regression(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker, stranger = await register(client), await register(client)
        request_id, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        progress = {"phase": "enhancing", "trackId": "track-1", "trackIndex": 0,
                    "trackCount": 2, "completedChunks": 0, "totalChunks": 1}

        async def post(value, credentials=worker, lease_token=leased["leaseToken"]):
            return await client.post(f"/v1/jobs/{job.job_id}/progress", json={
                **credentials, "leaseToken": lease_token, "progress": value,
            })

        assert (await post(progress, {**worker, "token": "wrong"})).status_code == 401
        assert (await post(progress, stranger)).status_code == 403
        assert (await post(progress, lease_token="wrong")).status_code == 403
        assert (await post(progress)).status_code == 200
        for bad in ({"trackId": "foreign"}, {"trackCount": 3}, {"completedChunks": 2}, {"totalChunks": 999999},
                    {"phase": "encoding"}, {"trackIndex": 1, "trackId": "track-2"}):
            assert (await post({**progress, **bad})).status_code == 422
        finished = {**progress, "completedChunks": 1, "phase": "encoding"}
        assert (await post(finished)).status_code == 200
        assert (await post(progress)).status_code == 422
        status = (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).json()
        assert status["progress"] == finished
        assert not {"payload", "tracks", "sourceSha256", "model"} & status.keys()
        assert (await post({**progress, "trackIndex": 1, "trackId": "track-2"})).status_code == 200
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert (await post(finished)).status_code == 404
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["model", "track", "order", "source", "clock", "hash", "bytes", "chunks", "wav-clock", "truncated"])
async def test_malformed_result_cannot_replace_originals(tmp_path, change):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        outputs = (wav(), wav())
        metadata = result(payload())
        track = metadata["tracks"][0]
        if change == "model": metadata["model"] = "zipenhancer-webgpu-other"
        elif change == "track": track["trackLabel"] = "different"
        elif change == "order": metadata["tracks"].reverse()
        elif change == "source": track["sourceSha256"] = "0" * 64
        elif change == "clock": track["sampleRate"] = 8000
        elif change == "hash": track["wavSha256"] = "0" * 64
        elif change == "bytes": track["totalBytes"] += 2
        elif change == "chunks": track["chunkCount"] = 2
        else:
            bad = bytearray(wav())
            if change == "wav-clock": struct.pack_into("<I", bad, 24, 8000)
            else: bad = bad[:-2]
            outputs = (bytes(bad), wav())
            track["wavSha256"] = hashlib.sha256(outputs[0]).hexdigest()
        assert (await complete(client, worker, leased, payload(), outputs=outputs, metadata=metadata)).status_code == 422
        assert (await pending).status_code == 503
        assert_clean(app, job)


@pytest.mark.anyio
async def test_completion_authentication_precedes_upload_and_duplicate_json_is_rejected(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker, stranger = await register(client), await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, payload(), headers={"Authorization": f"Bearer {OTHER_OWNER}"})).status_code == 403
        assert (await complete(client, stranger, leased, payload())).status_code == 403
        assert not job.result.done()
        response = await client.post(f"/v1/jobs/{job.job_id}/complete", json={
            **worker, "leaseToken": leased["leaseToken"], "result": result(payload()),
        })
        assert response.status_code == 422
        assert (await pending).status_code == 503
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["hash", "clock", "duplicate", "extra", "nan", "truncated", "riff", "oversized", "duration"])
async def test_original_validation_rejects_before_enqueue(tmp_path, change):
    originals = (wav(), wav())
    body = payload(originals)
    changes = {}
    if change == "hash": body["tracks"][0]["sourceSha256"] = "0" * 64
    elif change == "clock": body["tracks"][0]["frameCount"] += 1
    elif change == "duplicate": body["tracks"][1]["fieldName"] = "audio:1"
    elif change == "extra": body["transcript"] = "must not be accepted"
    elif change == "nan": originals = (wav(floating=True, nonfinite=True), wav())
    elif change == "truncated": originals = (wav()[:-2], wav())
    elif change == "riff": originals = (wav() + b"extra", wav())
    elif change == "oversized": changes = {"max_track_bytes": 300}
    elif change == "duration": changes = {"max_audio_seconds": 0.001}
    if change in ("nan", "truncated", "riff"):
        body = payload(originals)
    async with environment(tmp_path, **changes) as (app, client):
        response = await submit(client, str(uuid.uuid4()), body, originals)
        assert response.status_code == (413 if change in ("oversized", "duration") else 422)
        assert app.state.coordinator.inflight == 0 and not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_header_admission_and_release_guards(tmp_path):
    async with environment(tmp_path, max_inflight_requests=1, require_current_release=True) as (app, client):
        await register(client)
        request_id, pending, job = await admitted(app, client)
        assert (await submit(client, str(uuid.uuid4()))).status_code == 429
        headers = owner_headers(str(uuid.uuid4()))
        for missing, expected in (("X-Babel-Local-Engine", 403), ("X-Babel-Request-Id", 400),
                                  ("Authorization", 401), ("X-Babel-Inference-Release", 426)):
            reduced = {key: value for key, value in headers.items() if key.lower() != missing.lower()}
            response = await client.post("/v1/enhance", headers=reduced, data={"payload": json.dumps(payload())}, files=files())
            assert response.status_code == expected
        pending.cancel()
        with pytest.raises(asyncio.CancelledError): await pending
        assert_clean(app, job)


@pytest.mark.anyio
@pytest.mark.parametrize("cancel", [False, True])
async def test_stream_retains_files_and_admission_until_send_finishes_or_cancels(tmp_path, cancel):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        entered, release = asyncio.Event(), asyncio.Event()

        async def held_app(scope, receive, send):
            async def held_send(message):
                if scope["path"] == "/v1/enhance" and message["type"] == "http.response.start":
                    entered.set()
                    await release.wait()
                await send(message)
            await app(scope, receive, held_send)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=held_app), base_url="http://coordinator") as owner:
            _, pending, job = await admitted(app, owner)
            leased = await lease(client, worker)
            assert (await complete(client, worker, leased, payload())).status_code == 200
            await asyncio.wait_for(entered.wait(), timeout=3)
            assert app.state.coordinator.inflight == 1
            assert all(path.exists() for path in (*job.paths.values(), *job.output_paths.values()))
            if cancel:
                pending.cancel()
                with pytest.raises(asyncio.CancelledError): await pending
            else:
                release.set()
                assert (await pending).status_code == 200
            assert_clean(app, job)


@pytest.mark.anyio
async def test_http_disconnect_revokes_lease_and_removes_originals(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        request_id = str(uuid.uuid4())
        request = httpx.Request("POST", "http://coordinator/v1/enhance", headers=owner_headers(request_id),
                                data={"payload": json.dumps(payload())}, files=files())
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": request.read(), "more_body": False})
        admitted_event = asyncio.Event()
        enqueue = app.state.coordinator.queue_for_swarm
        def notify(job):
            enqueue(job)
            admitted_event.set()
        app.state.coordinator.queue_for_swarm = notify
        sent = []
        async def send(message): sent.append(message)
        pending = asyncio.create_task(app({
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/v1/enhance", "raw_path": b"/v1/enhance", "query_string": b"",
            # HTTPX preserves caller header casing; ASGI requires lowercase names,
            # just as HTTPX's ASGITransport supplies for the other route tests.
            "headers": [(name.lower(), value) for name, value in request.headers.raw],
            "client": ("127.0.0.1", 1), "server": ("coordinator", 80),
        }, incoming.get, send))
        await asyncio.wait_for(admitted_event.wait(), timeout=3)
        job = app.state.coordinator.by_request_id[request_id]
        leased = await lease(client, worker)
        incoming.put_nowait({"type": "http.disconnect"})
        await asyncio.wait_for(pending, timeout=3)
        assert sent[0]["status"] == 499
        assert (await complete(client, worker, leased, payload())).status_code == 404
        assert_clean(app, job)


@pytest.mark.anyio
async def test_multipart_completion_uses_binary_body_limit_not_json_worker_limit(monkeypatch):
    monkeypatch.setattr(coordinator_module, "WORKER_BODY_BYTES", 16)
    async def app(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    limited = WorkerBodyLimitMiddleware(app, max_bytes=64)
    for path, content_type, size, expected in (
        ("/v1/jobs/job/complete", b"multipart/form-data; boundary=test", 32, 200),
        ("/v1/jobs/job/complete", b"application/json", 32, 413),
        ("/v1/jobs/job/complete", b"multipart/form-data; boundary=test", 65, 413),
        ("/v1/workers/register", b"multipart/form-data", 32, 413),
    ):
        sent = []
        async def receive(): return {"type": "http.request", "body": b"x" * size}
        async def send(message): sent.append(message)
        await limited({"type": "http", "path": path, "headers": [(b"content-type", content_type)]}, receive, send)
        assert sent[0]["status"] == expected


@pytest.mark.anyio
async def test_parser_closes_partial_spools_on_asgi_body_limit(monkeypatch):
    from l0_draft_engine import enhancement
    class Spool:
        closed = False
        def close(self): self.closed = True
    spool = Spool()
    class Parser:
        def __init__(self, *args, **kwargs): self._files_to_close_on_error = [spool]
        async def parse(self): raise BodyTooLarge
    monkeypatch.setattr(enhancement, "MultiPartParser", Parser)
    with pytest.raises(BodyTooLarge):
        await read_multipart(Request({"type": "http", "headers": []}))
    assert spool.closed


@pytest.mark.anyio
async def test_owner_cancel_interrupts_stalled_result_upload_and_deletes_partial_output(tmp_path, monkeypatch):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        started = asyncio.Event()
        copy = coordinator_module.copy_enhancement_audio

        async def stalled_copy(upload, path, identity, **kwargs):
            await copy(upload, path, identity, **kwargs)
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(coordinator_module, "copy_enhancement_audio", stalled_copy)
        uploading = asyncio.create_task(complete(client, worker, leased, payload()))
        await asyncio.wait_for(started.wait(), timeout=3)
        directory = next(iter(job.paths.values())).parent
        assert any(directory.glob("enhanced-*.wav"))
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=3)
        with pytest.raises(asyncio.CancelledError):
            await uploading
        assert not directory.exists()
        assert_clean(app, job)


@pytest.mark.anyio
async def test_duplicate_owner_request_cannot_remove_original_pending_job(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        request_id, pending, job = await admitted(app, client)
        assert (await submit(client, request_id)).status_code == 409
        assert app.state.coordinator.by_request_id[request_id] is job
        assert app.state.coordinator.inflight == 1
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_queued_owner_abort_removes_unleased_work(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        request_id, pending, job = await admitted(app, client)
        assert job.phase == "queued" and job.worker_id is None
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
        assert (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).status_code == 404
        assert_clean(app, job)


@pytest.mark.anyio
async def test_oversized_result_is_rejected_before_reading_and_worker_can_finish_valid_pair(tmp_path):
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        denied = await client.post(f"/v1/jobs/{job.job_id}/complete", content=b"", headers={
            "Content-Type": "multipart/form-data; boundary=test",
            "Content-Length": "12001", "Authorization": f"Bearer {leased['leaseToken']}",
        })
        assert denied.status_code == 413 and not job.result.done()
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_WORKERS_1_worker_registry_is_bounded_and_prunes_idle_workers_first(tmp_path: Path) -> None:
    """contract C-WORKERS-1: worker registrations are capped (COORDINATOR_MAX_WORKERS); idle workers are pruned first."""
    async with environment(tmp_path, max_workers=2, worker_idle_seconds=0.05) as (_, client):
        await register(client)
        await register(client)
        full = await client.post("/v1/workers/register", headers=RELEASE_HEADERS, json={
            "modelBundleSchema": "babel-browser-model-bundle-v3", "modelRelease": RELEASE_ID, "protocolVersion": 3,
        })
        assert full.status_code == 503
        assert full.headers["Retry-After"]
        await asyncio.sleep(0.1)
        await register(client)


async def until(condition, timeout: float = 3) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


async def idle(client, worker) -> None:
    """A poll that finds nothing; it also marks the volunteer as at hand."""
    assert (await client.post("/v1/workers/lease", json=worker, headers=RELEASE_HEADERS)).status_code == 204


async def report_error(client, worker, leased) -> None:
    assert (await client.post(f"/v1/jobs/{leased['jobId']}/complete", json={
        **worker, "leaseToken": leased["leaseToken"], "error": "GPU device\nlost",
    })).status_code == 200


async def raw_request(app, request: httpx.Request, body: list[bytes], send, *, pause: float = 0) -> None:
    """Call the app as an ASGI server would: the request body arrives piece by piece, ``pause`` seconds
    apart, ``send`` receives the response messages, and the peer stays connected afterwards."""
    pieces = list(body) or [b""]

    async def receive():
        if not pieces:
            await asyncio.Event().wait()
        await asyncio.sleep(pause)
        return {"type": "http.request", "body": pieces.pop(0), "more_body": bool(pieces)}

    await app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": request.method,
        "scheme": "http", "path": request.url.path, "raw_path": request.url.raw_path, "query_string": b"",
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
        "client": ("127.0.0.1", 1), "server": ("coordinator", 80),
    }, receive, send)


def long_wav(frames: int = 150_000) -> tuple[bytes, int]:
    """A mono PCM16 WAV several download chunks long, and its frame count."""
    samples = b"\x00\x10" * frames
    return (b"RIFF" + struct.pack("<I", 36 + len(samples)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 16_000, 32_000, 2, 16)
            + b"data" + struct.pack("<I", len(samples)) + samples), frames


async def fail_then_complete(app, client, failing, healthy) -> httpx.Response:
    """One denoise request that ``failing`` errors on while ``healthy`` is busy with another one, as in
    production: the coordinator hands work to the measured-faster volunteer whenever it is idle."""
    state = app.state.coordinator
    _, other, other_job = await admitted(app, client)
    _, pending, job = await admitted(app, client)
    busy = await lease(client, healthy)
    assert busy["jobId"] == other_job.job_id
    leased = await lease(client, failing)
    assert leased["jobId"] == job.job_id
    await report_error(client, failing, leased)
    await until(lambda: job.job_id in state.waiting)
    assert (await complete(client, healthy, busy, payload())).status_code == 200
    assert (await other).status_code == 200
    taken_over = await lease(client, healthy)
    assert taken_over["jobId"] == job.job_id
    assert (await complete(client, healthy, taken_over, payload())).status_code == 200
    return await pending


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["error", "bad-result"])
async def test_contract_C_VOLUNTEER_1_failed_volunteer_hands_the_denoise_job_to_another_volunteer(tmp_path, failure):
    """contract C-VOLUNTEER-1: a volunteer's error or bad result moves the denoise job to another volunteer at hand."""
    async with environment(tmp_path) as (app, client):
        failing, healthy = await register(client), await register(client)
        request_id, pending, job = await admitted(app, client)
        first = await lease(client, failing)
        await idle(client, healthy)
        if failure == "error":
            await report_error(client, failing, first)
        else:
            metadata = result(payload())
            metadata["tracks"][0]["wavSha256"] = "0" * 64
            assert (await complete(client, failing, first, payload(), metadata=metadata)).status_code == 422
        await until(lambda: job.job_id in app.state.coordinator.waiting)
        status = (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).json()
        assert status["status"] == "queued" and status["position"] == 1
        await idle(client, failing)  # never offered the job it failed
        second = await lease(client, healthy)
        assert second["jobId"] == job.job_id and second["leaseToken"] != first["leaseToken"]
        assert (await complete(client, failing, first, payload())).status_code == 403, "the lost lease cannot complete"
        assert (await complete(client, healthy, second, payload())).status_code == 200
        response = await pending
        assert response.status_code == 200
        assert set(multipart_result(response)) == {"result", "audio:1", "audio:2"}
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_1_a_denoise_request_tries_three_volunteers_and_blames_none_when_all_fail(tmp_path):
    """contract C-VOLUNTEER-1: at most three volunteers per request; C-VOLUNTEER-3: a job nobody completes bans nobody."""
    async with environment(tmp_path) as (app, client):
        workers = [await register(client, client_id=str(uuid.UUID(int=index))) for index in range(1, 5)]
        _, pending, job = await admitted(app, client)
        for attempt, worker in enumerate(workers[:3]):
            leased = await lease(client, worker)
            for other in workers[attempt + 1:]:
                await idle(client, other)
            await report_error(client, worker, leased)
            if attempt < 2:
                await until(lambda: job.job_id in app.state.coordinator.waiting)
        response = await pending
        assert response.status_code == 503 and "Originals are unchanged" in response.text
        await idle(client, workers[3])
        assert not app.state.coordinator.standings
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_1_denoise_job_waits_past_the_queue_limit_for_a_busy_volunteer(tmp_path):
    """contract C-VOLUNTEER-1: a queued denoise job waits for a volunteer that is busy with other work."""
    async with environment(tmp_path, queue_seconds=0.05, enhance_queue_seconds=10) as (app, client):
        worker = await register(client)
        await idle(client, worker)
        _, first, first_job = await admitted(app, client)
        busy = await lease(client, worker)
        assert busy["jobId"] == first_job.job_id
        _, second, second_job = await admitted(app, client)
        await asyncio.sleep(0.3)
        assert not second.done(), "still queued behind the busy volunteer after queue_seconds"
        assert (await complete(client, worker, busy, payload())).status_code == 200
        assert (await first).status_code == 200
        queued = await lease(client, worker)
        assert queued["jobId"] == second_job.job_id
        assert (await complete(client, worker, queued, payload())).status_code == 200
        assert (await second).status_code == 200
        assert_clean(app, second_job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_1_extended_wait_ends_once_no_volunteer_is_at_hand(tmp_path, monkeypatch):
    """contract C-VOLUNTEER-1: the longer denoise wait lasts only while a volunteer that may take the job is at hand."""
    monkeypatch.setattr(coordinator_module, "QUEUE_RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(coordinator_module, "VOLUNTEER_AT_HAND_SECONDS", 0.2)
    async with environment(tmp_path, queue_seconds=0.05, enhance_queue_seconds=10) as (app, client):
        worker = await register(client)
        await idle(client, worker)
        _, first, first_job = await admitted(app, client)
        busy = await lease(client, worker)
        _, second, second_job = await admitted(app, client)
        await asyncio.sleep(0.4)
        assert not second.done(), "waiting for the busy volunteer"
        assert (await complete(client, worker, busy, payload())).status_code == 200
        assert (await first).status_code == 200
        response = await asyncio.wait_for(second, timeout=3)  # the volunteer finished and never polled again
        assert response.status_code == 503 and "Originals are unchanged" in response.text
        assert_clean(app, second_job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_1_denoise_wait_never_shortens_the_queue_limit(tmp_path):
    """contract C-VOLUNTEER-1: with nobody at hand a denoise job still waits the whole COORDINATOR_QUEUE_SECONDS."""
    async with environment(tmp_path, queue_seconds=2, enhance_queue_seconds=0.05) as (app, client):
        _, pending, job = await admitted(app, client)
        await asyncio.sleep(0.4)
        assert not pending.done()
        worker = await register(client)
        leased = await lease(client, worker)
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_1_failed_volunteers_unfinished_download_does_not_hold_the_audio(tmp_path):
    """contract C-VOLUNTEER-1: a failed volunteer's download is cut, so the next volunteer gets the audio at once."""
    async with environment(tmp_path) as (app, client):
        failing, healthy = await register(client), await register(client)
        _, pending, job = await admitted(app, client)
        first = await lease(client, failing)
        stalled = asyncio.Event()

        async def blocked_send(message):
            if message["type"] == "http.response.body":
                stalled.set()
                await asyncio.Event().wait()

        download = asyncio.create_task(raw_request(app, client.build_request(
            "GET", first["audio"][0]["url"], headers={"Authorization": f"Bearer {first['leaseToken']}"},
        ), [], blocked_send))
        await asyncio.wait_for(stalled.wait(), timeout=3)
        assert job.io_lock.locked()
        await idle(client, healthy)
        await report_error(client, failing, first)
        await until(lambda: job.job_id in app.state.coordinator.waiting)
        second = await lease(client, healthy)
        fetched = await asyncio.wait_for(client.get(second["audio"][0]["url"], headers={
            "Authorization": f"Bearer {second['leaseToken']}"}), timeout=3)
        assert fetched.status_code == 200 and fetched.content == wav()
        with pytest.raises(asyncio.CancelledError):
            await download
        assert (await complete(client, healthy, second, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_2_silent_volunteer_loses_the_lease_to_another_volunteer(tmp_path):
    """contract C-VOLUNTEER-2: a denoise lease with no volunteer contact for the silence limit is re-queued."""
    async with environment(tmp_path, lease_silence_seconds=0.5) as (app, client):
        silent, healthy = await register(client), await register(client)
        _, pending, job = await admitted(app, client)
        first = await lease(client, silent)
        leased_at = job.lease_seen
        while (response := await client.post("/v1/workers/lease", json=healthy)).status_code == 204:
            assert time.monotonic() - leased_at < 5
            await asyncio.sleep(0.02)
        assert time.monotonic() - leased_at >= 0.5, "not before the silence limit"
        second = response.json()
        assert second["jobId"] == job.job_id
        assert (await complete(client, silent, first, payload())).status_code == 403
        assert (await complete(client, healthy, second, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_2_volunteer_that_keeps_reporting_keeps_the_lease(tmp_path):
    """contract C-VOLUNTEER-2: progress reports and audio downloads are contact; a working volunteer is not cut off."""
    async with environment(tmp_path, lease_silence_seconds=1) as (app, client):
        worker, healthy = await register(client), await register(client)
        _, pending, job = await admitted(app, client)
        leased = await lease(client, worker)
        progress = {"phase": "loading-model", "trackId": "track-1", "trackIndex": 0,
                    "trackCount": 2, "completedChunks": 0, "totalChunks": 0}
        started = time.monotonic()
        for round_index in range(10):
            await asyncio.sleep(0.2)
            await idle(client, healthy)
            if round_index % 2:
                assert (await client.get(leased["audio"][0]["url"], headers={
                    "Authorization": f"Bearer {leased['leaseToken']}"})).status_code == 200
            else:
                assert (await client.post(f"/v1/jobs/{job.job_id}/progress", json={
                    **worker, "leaseToken": leased["leaseToken"], "progress": progress})).status_code == 200
        assert time.monotonic() - started > 1.5, "well past the silence limit"
        assert (await complete(client, worker, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert not job.failures
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_2_transfers_that_keep_moving_outlast_the_silence_limit(tmp_path):
    """contract C-VOLUNTEER-2: one download or upload that keeps moving is contact, however long it takes."""
    original, frames = long_wav()
    async with environment(tmp_path, lease_silence_seconds=0.5, max_track_bytes=400_000,
                           max_request_bytes=900_000) as (app, client):
        worker, healthy = await register(client), await register(client)
        body = payload((original, wav()))
        body["tracks"][0]["frameCount"] = frames
        _, pending, job = await admitted(app, client, body=body, originals=(original, wav()))
        leased = await lease(client, worker)
        await idle(client, healthy)
        received = []

        async def slow_send(message):
            if message["type"] == "http.response.body":
                received.append(message["body"])
                await asyncio.sleep(0.25)

        started = time.monotonic()
        await raw_request(app, client.build_request("GET", leased["audio"][0]["url"], headers={
            "Authorization": f"Bearer {leased['leaseToken']}"}), [], slow_send)
        assert b"".join(received) == original and len(received) >= 4
        assert time.monotonic() - started > 0.9 and not job.failures, "a moving download is not silence"

        upload = client.build_request("POST", f"/v1/jobs/{leased['jobId']}/complete", data={"payload": json.dumps({
            **worker, "leaseToken": leased["leaseToken"], "result": result(body, (original, wav())),
        })}, files=files((original, wav())), headers={**RELEASE_HEADERS, "Authorization": f"Bearer {leased['leaseToken']}"})
        content = upload.read()
        pieces = [content[offset:offset + len(content) // 5 + 1] for offset in range(0, len(content), len(content) // 5 + 1)]
        sent = []

        async def record(message):
            sent.append(message)

        started = time.monotonic()
        await raw_request(app, upload, pieces, record, pause=0.25)
        assert sent[0]["status"] == 200, sent
        assert time.monotonic() - started > 0.9 and not job.failures, "a moving upload is not silence"
        response = await pending
        assert response.status_code == 200 and multipart_result(response)["audio:1"] == original
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_2_stalled_upload_is_cut_and_cannot_fail_the_next_volunteer(tmp_path, monkeypatch):
    """contract C-VOLUNTEER-2: an upload that stops moving is silence; cutting it leaves the next lease intact."""
    async with environment(tmp_path, lease_silence_seconds=0.5) as (app, client):
        stalling, healthy = await register(client), await register(client)
        _, pending, job = await admitted(app, client)
        first = await lease(client, stalling)
        stalled = asyncio.Event()
        copy = coordinator_module.copy_enhancement_audio

        async def copy_once_stalled(upload, path, identity, **kwargs):
            await copy(upload, path, identity, **kwargs)
            if not stalled.is_set():
                stalled.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(coordinator_module, "copy_enhancement_audio", copy_once_stalled)
        uploading = asyncio.create_task(complete(client, stalling, first, payload()))
        await asyncio.wait_for(stalled.wait(), timeout=3)
        await idle(client, healthy)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(uploading, timeout=5)
        await until(lambda: job.job_id in app.state.coordinator.waiting)
        second = await lease(client, healthy)
        await asyncio.sleep(0.05)  # the cut upload has unwound by now
        assert not job.result.done(), "the cut upload must not fail the new lease"
        assert (await complete(client, healthy, second, payload())).status_code == 200
        response = await pending
        assert response.status_code == 200 and multipart_result(response)["audio:1"] == wav()
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_3_two_failures_others_complete_ban_the_client_from_denoising(tmp_path):
    """contract C-VOLUNTEER-3: two failures in a row on jobs another volunteer completes stop denoise leases,
    across re-registration, doubling on a repeat; one completed job clears the record."""
    async with environment(tmp_path, ban_seconds=30) as (app, client):
        state = app.state.coordinator
        failing = await register(client, client_id=CLIENT_ID)
        healthy = await register(client, client_id=OTHER_CLIENT_ID)
        key = f"client:{CLIENT_ID}"
        assert (await fail_then_complete(app, client, failing, healthy)).status_code == 200
        assert state.standings[key].strikes == 1 and not state.banned(state.workers[failing["workerId"]])
        assert (await fail_then_complete(app, client, failing, healthy)).status_code == 200
        assert 25 < state.standings[key].banned_until - time.monotonic() <= 30

        _, pending, job = await admitted(app, client)
        await idle(client, failing)
        again = await register(client, client_id=CLIENT_ID)
        await idle(client, again)  # the ban follows the client instance into a new registration
        leased = await lease(client, healthy)
        assert (await complete(client, healthy, leased, payload())).status_code == 200
        assert (await pending).status_code == 200

        state.standings[key].banned_until = time.monotonic() - 1  # the ban ran out
        assert (await fail_then_complete(app, client, again, healthy)).status_code == 200
        assert 55 < state.standings[key].banned_until - time.monotonic() <= 60, "a repeat doubles the ban"

        state.standings[key].banned_until = time.monotonic() - 1
        _, pending, job = await admitted(app, client)
        state.workers[healthy["workerId"]].last_poll = None  # not just polled: the probation job goes to ``again``
        leased = await lease(client, again)
        assert (await complete(client, again, leased, payload())).status_code == 200
        assert (await pending).status_code == 200
        record = state.standings[key]
        assert (record.strikes, record.bans) == (0, 0) and not state.banned(state.workers[again["workerId"]]), \
            "one completed job clears the record"
        assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_3_failure_before_the_volunteers_own_completed_job_does_not_count(tmp_path):
    """contract C-VOLUNTEER-3: failures in a row means in the volunteer's own order, not the order jobs get finished."""
    async with environment(tmp_path, ban_seconds=30) as (app, client):
        state = app.state.coordinator
        volunteer = await register(client, client_id=CLIENT_ID)
        healthy = await register(client, client_id=OTHER_CLIENT_ID)
        _, other, other_job = await admitted(app, client)
        _, failed, failed_job = await admitted(app, client)
        busy = await lease(client, healthy)
        first = await lease(client, volunteer)
        assert (busy["jobId"], first["jobId"]) == (other_job.job_id, failed_job.job_id)
        await report_error(client, volunteer, first)
        await until(lambda: failed_job.job_id in state.waiting)
        _, next_request, next_job = await admitted(app, client)
        second = await lease(client, volunteer)  # skips the job it failed, takes the next one and completes it
        assert second["jobId"] == next_job.job_id
        assert (await complete(client, volunteer, second, payload())).status_code == 200
        assert (await next_request).status_code == 200
        assert (await complete(client, healthy, busy, payload())).status_code == 200
        assert (await other).status_code == 200
        taken_over = await lease(client, healthy)  # only now does someone else finish the failed job
        assert (await complete(client, healthy, taken_over, payload())).status_code == 200
        assert (await failed).status_code == 200
        assert state.standings[f"client:{CLIENT_ID}"].strikes == 0
        state.workers[volunteer["workerId"]].last_poll = None  # not just polled, so ``healthy`` is not passed over
        assert (await fail_then_complete(app, client, volunteer, healthy)).status_code == 200
        assert state.standings[f"client:{CLIENT_ID}"].strikes == 1
        assert not state.banned(state.workers[volunteer["workerId"]]), "failure, success, failure is not two in a row"


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_3_record_follows_the_public_address_not_a_claimed_client_id(tmp_path):
    """contract C-VOLUNTEER-3: the record follows the public address the proxy reports; a client id sent from
    elsewhere touches nobody else's record, and two registrations at one address are one volunteer."""
    async with environment(tmp_path, ban_seconds=30) as (app, client):
        state = app.state.coordinator
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("8.8.8.8", 1)),
                                     base_url="http://coordinator") as remote:
            failing = await register(remote, client_id=OTHER_CLIENT_ID)  # claims the healthy volunteer's client id
            sibling = await register(remote)
            healthy = await register(client, client_id=OTHER_CLIENT_ID)
            anonymous = await register(client)
            assert state.workers[failing["workerId"]].identity == state.workers[sibling["workerId"]].identity == "ip:8.8.8.8"
            assert state.workers[healthy["workerId"]].identity == f"client:{OTHER_CLIENT_ID}"
            assert state.workers[anonymous["workerId"]].identity == f"worker:{anonymous['workerId']}"

            _, other, other_job = await admitted(app, client)
            _, pending, job = await admitted(app, client)
            busy = await lease(client, healthy)
            leased = await lease(remote, failing)
            assert (busy["jobId"], leased["jobId"]) == (other_job.job_id, job.job_id)
            await report_error(remote, failing, leased)
            await until(lambda: job.job_id in state.waiting)
            await idle(remote, sibling)  # the same address is not offered the job it failed
            assert (await complete(client, healthy, busy, payload())).status_code == 200
            assert (await other).status_code == 200
            taken_over = await lease(client, healthy)
            assert (await complete(client, healthy, taken_over, payload())).status_code == 200
            assert (await pending).status_code == 200
            assert state.standings["ip:8.8.8.8"].strikes == 1

            assert (await fail_then_complete(app, client, sibling, healthy)).status_code == 200
            assert state.banned(state.workers[failing["workerId"]]) and state.banned(state.workers[sibling["workerId"]])
            assert not state.banned(state.workers[healthy["workerId"]]), "the claimed client id did not carry the ban over"
            _, pending, job = await admitted(app, client)
            await idle(remote, await register(remote))  # same address, new registration: still banned
            leased = await lease(client, healthy)
            assert (await complete(client, healthy, leased, payload())).status_code == 200
            assert (await pending).status_code == 200
            assert_clean(app, job)


@pytest.mark.anyio
async def test_contract_C_VOLUNTEER_4_owner_progress_never_moves_backwards_when_the_job_changes_volunteers(tmp_path):
    """contract C-VOLUNTEER-4: the owner sees the furthest progress until the volunteer that took over passes it."""
    async with environment(tmp_path) as (app, client):
        failing, healthy = await register(client), await register(client)
        request_id, pending, job = await admitted(app, client)

        async def post(worker, leased, value) -> int:
            return (await client.post(f"/v1/jobs/{job.job_id}/progress", json={
                **worker, "leaseToken": leased["leaseToken"], "progress": value})).status_code

        async def shown() -> dict:
            return (await client.get(f"/v1/queue/{request_id}", headers=owner_headers(request_id))).json()["progress"]

        loading = {"phase": "loading-model", "trackId": "track-1", "trackIndex": 0,
                   "trackCount": 2, "completedChunks": 0, "totalChunks": 0}
        enhanced = {**loading, "phase": "enhancing", "completedChunks": 1, "totalChunks": 1}
        first = await lease(client, failing)
        await idle(client, healthy)
        assert await post(failing, first, loading) == 200 and await post(failing, first, enhanced) == 200
        await report_error(client, failing, first)
        await until(lambda: job.job_id in app.state.coordinator.waiting)
        assert await shown() == enhanced
        second = await lease(client, healthy)
        assert await post(healthy, second, loading) == 200, "the new volunteer starts its own chain"
        assert await shown() == enhanced, "the owner's view does not move backwards"
        encoding = {**enhanced, "phase": "encoding"}
        assert await post(healthy, second, enhanced) == 200 and await post(healthy, second, encoding) == 200
        assert await shown() == encoding
        assert (await complete(client, healthy, second, payload())).status_code == 200
        assert (await pending).status_code == 200
        assert_clean(app, job)
