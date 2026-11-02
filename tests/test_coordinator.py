from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import wave

import httpx
import pytest

from l0_draft_engine import coordinator as coordinator_module
from l0_draft_engine.coordinator import CoordinatorSettings, TimingCache, create_app
from l0_draft_engine.schemas import TranscriptionResponse
from l0_draft_engine.inference_release import RELEASE_ID


TOKEN = "a" * 43
OTHER_TOKEN = "b" * 43
CACHE_ROOT: Path | None = None


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path: Path):
    global CACHE_ROOT
    CACHE_ROOT = tmp_path
    yield
    CACHE_ROOT = None




@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def wav_bytes() -> bytes:
    result = io.BytesIO()
    with wave.open(result, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x00\x01" * 1600)
    return result.getvalue()


def payload(task_id: str = "task-1") -> dict[str, object]:
    return {
        "taskId": task_id,
        "tracks": [
            {"lane": "speaker-1", "fieldName": "audio:1"},
            {"lane": "speaker-2", "fieldName": "audio:2"},
        ],
    }


def draft_result() -> dict[str, object]:
    return {
        "rows": [{"id": "row-1", "lane": "speaker-1", "startSeconds": 0,
                  "endSeconds": 0.1, "text": "Привет."}],
        "summary": {"rowCount": 1}, "models": {"asr": "browser", "release": RELEASE_ID},
    }


def timing_result(task_id: str = "task-1") -> dict[str, object]:
    return {
        "taskId": task_id,
        "tracks": [
            {"lane": "speaker-1", "punctuationLabels": [2], "tokens": [{"id": "token-1", "text": "Привет",
                                                 "startSeconds": 0, "endSeconds": 0.1}],
             "segments": [{"id": "segment-1", "startSeconds": 0, "endSeconds": 0.1,
                           "startSample": 0, "endSample": 1600, "sampleRate": 16_000}],
             "sampleRate": 16_000, "pcmSha256": "a" * 64},
            {"lane": "speaker-2", "punctuationLabels": [], "tokens": [], "segments": [],
             "sampleRate": 16_000, "pcmSha256": "b" * 64},
        ],
        "summary": {"tokenCount": 1}, "models": {"asr": "browser", "release": RELEASE_ID},
    }


def settings(**changes: object) -> CoordinatorSettings:
    assert CACHE_ROOT is not None
    return CoordinatorSettings(
        backend_urls=("http://trusted",), max_track_bytes=4096,
        max_request_bytes=12_000, cache_dir=CACHE_ROOT, **changes,
    )


async def submit(client: httpx.AsyncClient, operation: str, request_id: str,
                 *, task_id: str = "task-1", first: bytes | None = None,
                 token: str = TOKEN, request_payload: dict[str, object] | None = None) -> httpx.Response:
    return await client.post(
        f"/v1/{operation}",
        data={"payload": json.dumps(payload(task_id) if request_payload is None else request_payload)},
        files={"audio:1": ("first.wav", first if first is not None else wav_bytes(), "audio/wav"),
               "audio:2": ("second.wav", wav_bytes(), "audio/wav")},
        headers={"X-Babel-Local-Engine": "1", "X-Babel-Request-Id": request_id,
                 "Authorization": f"Bearer {token}"},
    )


async def draft(client: httpx.AsyncClient, request_id: str, *,
                task_id: str = "task-1", token: str = TOKEN) -> httpx.Response:
    return await client.post("/v1/draft", json={"taskId": task_id},
                             headers={"X-Babel-Request-Id": request_id,
                                      "Authorization": f"Bearer {token}"})


async def wait_for_status(client: httpx.AsyncClient, request_id: str) -> dict[str, object]:
    for _ in range(100):
        response = await client.get(f"/v1/queue/{request_id}")
        if response.status_code == 200:
            return response.json()
        await asyncio.sleep(0.01)
    raise AssertionError(f"request {request_id} was not admitted")


async def register(client: httpx.AsyncClient) -> dict[str, str]:
    response = await client.post(
        "/v1/workers/register", json={"modelBundleSchema": "babel-browser-model-bundle-v3", "modelRelease": RELEASE_ID,
                                      "protocolVersion": 3}
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.anyio
async def test_timing_first_inflight_join_arbitrary_worker_and_reload_cache() -> None:
    fallback_calls: list[str] = []

    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        fallback_calls.append(request.url.path)
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        first_worker = await register(client)
        second_worker = await register(client)
        task_id = "/recordings/first-take"
        first = asyncio.create_task(submit(client, "transcribe", "first", task_id=task_id))
        assert (await wait_for_status(client, "first"))["status"] == "queued"
        lease = (await client.post("/v1/workers/lease", json=first_worker)).json()
        assert lease["operation"] == "transcribe"
        assert (await client.get(lease["audio"][0]["url"])).status_code == 401
        assert (await client.get(lease["audio"][0]["url"], headers={
            "Authorization": f"Bearer {lease['leaseToken']}"
        })).content == wav_bytes()
        pending_draft = asyncio.create_task(draft(client, "punctuation", task_id=task_id))
        pending_lookup = asyncio.create_task(client.post(
            "/v1/timing/lookup", json={"taskId": task_id},
            headers={"Authorization": f"Bearer {TOKEN}"},
        ))
        pending_repeat = asyncio.create_task(submit(client, "transcribe", "joined", task_id=task_id))
        await asyncio.sleep(0)
        assert not pending_draft.done() and not pending_lookup.done() and not pending_repeat.done()
        assert (await client.post(f"/v1/jobs/{lease['jobId']}/complete", json={
            **first_worker, "leaseToken": lease["leaseToken"],
            "result": timing_result(task_id),
        })).status_code == 200
        timing, lookup, repeated = await asyncio.wait_for(
            asyncio.gather(first, pending_lookup, pending_repeat), timeout=3
        )
        assert timing.status_code == lookup.status_code == repeated.status_code == 200
        assert timing.json() == {**timing_result(task_id), "accessToken": TOKEN}
        assert lookup.json() == timing.json()
        assert repeated.json() == timing.json()
        draft_lease = (await client.post("/v1/workers/lease", json=second_worker)).json()
        assert (await client.post("/v1/workers/lease", json=first_worker)).status_code == 204
        assert draft_lease["operation"] == "draft"
        assert draft_lease["audio"] == []
        assert draft_lease["payload"]["timing"] == timing_result(task_id)
        assert (await client.post(f"/v1/jobs/{draft_lease['jobId']}/complete", json={
            **second_worker, "leaseToken": draft_lease["leaseToken"], "result": draft_result(),
        })).status_code == 200
        assert (await asyncio.wait_for(pending_draft, timeout=3)).json() == draft_result()
        assert (await client.get("/v1/queue/first")).json()["status"] == "completed"
        assert (await client.post("/v1/timing/lookup", json={"taskId": task_id})).status_code == 404
        assert (await client.post("/v1/timing/lookup", json={"taskId": task_id},
                                  headers={"Authorization": f"Bearer {OTHER_TOKEN}"})).status_code == 404
    reloaded = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=reloaded), base_url="http://coordinator") as client:
        cached = await client.post("/v1/timing/lookup", json={"taskId": task_id},
                                   headers={"Authorization": f"Bearer {TOKEN}"})
        assert cached.status_code == 200
        assert cached.json() == {**timing_result(task_id), "accessToken": TOKEN}
        assert (await submit(client, "transcribe", "repeat", task_id=task_id)).status_code == 200
        changed_audio = wav_bytes()[:-2] + b"\x02\x01"
        assert (await submit(client, "transcribe", "collision", task_id=task_id,
                             first=changed_audio)).status_code == 409
    assert fallback_calls == ["/v1/transcribe", "/v1/draft"]
    await upstream.aclose()

@pytest.mark.anyio
@pytest.mark.parametrize("large_lease_capacity", [False, True])
async def test_fresh_large_draft_never_leases_to_an_incapable_worker(large_lease_capacity: bool) -> None:
    timing = timing_result()
    track = timing["tracks"][0]
    track["tokens"] = [
        {"id": f"word-{index}", "text": "слово",
         "startSeconds": index / 4, "endSeconds": (index + 1) / 4}
        for index in range(1000)
    ]
    track["punctuationLabels"] = [0] * 999 + [2]
    track["segments"] = [{"id": "long-segment", "startSeconds": 0, "endSeconds": 250,
                          "startSample": 0, "endSample": 4_000_000, "sampleRate": 16_000}]
    fallback_calls = []

    def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        fallback_calls.append(request.url.path)
        assert request.url.path in ("/v1/transcribe", "/v1/draft")
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(queue_seconds=30), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        registration = {"modelBundleSchema": "babel-browser-model-bundle-v3",
                        "modelRelease": RELEASE_ID, "protocolVersion": 3}
        if large_lease_capacity:
            registration["maxLeaseBytes"] = 16 * 1024 * 1024
        registered = await client.post("/v1/workers/register", json=registration)
        assert registered.status_code == 200
        worker = registered.json()
        first = asyncio.create_task(submit(client, "transcribe", "fresh-long"))
        await wait_for_status(client, "fresh-long")
        leased = (await client.post("/v1/workers/lease", json=worker)).json()
        assert (await client.post(f"/v1/jobs/{leased['jobId']}/complete", json={
            **worker, "leaseToken": leased["leaseToken"], "result": timing,
        })).status_code == 200
        assert (await first).status_code == 200
        pending = asyncio.create_task(draft(client, "fresh-punctuation"))
        try:
            if large_lease_capacity:
                assert (await wait_for_status(client, "fresh-punctuation"))["status"] == "queued"
                response = await client.post("/v1/workers/lease", json=worker)
                assert 64 * 1024 < len(response.content) <= registration["maxLeaseBytes"]
                leased = response.json()
                assert leased["payload"]["timing"]["tracks"][0]["punctuationLabels"][-1] == 2
                assert (await client.post(f"/v1/jobs/{leased['jobId']}/complete", json={
                    **worker, "leaseToken": leased["leaseToken"], "result": draft_result(),
                })).status_code == 200
            response = await asyncio.wait_for(pending, timeout=3)
            assert response.status_code == (200 if large_lease_capacity else 503)
            if large_lease_capacity:
                assert response.json() == draft_result()
            assert fallback_calls == ["/v1/transcribe", "/v1/draft"]
            assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
            assert not app.state.coordinator.jobs
        finally:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
    await upstream.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("first_completed", [False, True], ids=["inflight", "cached"])
async def test_capabilities_transcribe_same_task_independently(first_completed: bool) -> None:
    def backend(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    second_result = timing_result()
    second_result["tracks"][0]["tokens"][0]["text"] = "Другой"
    expected = {
        TOKEN: {**timing_result(), "accessToken": TOKEN},
        OTHER_TOKEN: {**second_result, "accessToken": OTHER_TOKEN},
    }
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        first_worker = await register(client)
        second_worker = await register(client)
        first = asyncio.create_task(submit(client, "transcribe", "first-capability"))
        await wait_for_status(client, "first-capability")
        first_lease = (await client.post("/v1/workers/lease", json=first_worker)).json()
        if first_completed:
            assert (await client.post(f"/v1/jobs/{first_lease['jobId']}/complete", json={
                **first_worker, "leaseToken": first_lease["leaseToken"], "result": timing_result(),
            })).status_code == 200
            assert (await first).json() == expected[TOKEN]

        assert (await client.post("/v1/timing/lookup", json={"taskId": "task-1"},
                                  headers={"Authorization": f"Bearer {OTHER_TOKEN}"})).status_code == 404
        assert (await draft(client, "unauthorized", token=OTHER_TOKEN)).status_code == 404
        second = asyncio.create_task(submit(client, "transcribe", "second-capability", token=OTHER_TOKEN))
        await wait_for_status(client, "second-capability")
        # Once the first worker finished a job it holds a throughput score, so the
        # coordinator routes the next job to it rather than to the unmeasured worker.
        second_holder = first_worker if first_completed else second_worker
        second_lease = (await client.post("/v1/workers/lease", json=second_holder)).json()
        assert (await client.post(f"/v1/jobs/{second_lease['jobId']}/complete", json={
            **second_holder, "leaseToken": second_lease["leaseToken"], "result": second_result,
        })).status_code == 200
        assert (await second).json() == expected[OTHER_TOKEN]

        if not first_completed:
            pending_lookup = asyncio.create_task(client.post(
                "/v1/timing/lookup", json={"taskId": "task-1"},
                headers={"Authorization": f"Bearer {TOKEN}"},
            ))
            await asyncio.sleep(0)
            assert not pending_lookup.done()
            assert (await client.post(f"/v1/jobs/{first_lease['jobId']}/complete", json={
                **first_worker, "leaseToken": first_lease["leaseToken"], "result": timing_result(),
            })).status_code == 200
            first_response, first_lookup = await asyncio.wait_for(
                asyncio.gather(first, pending_lookup), timeout=3
            )
            assert first_response.json() == first_lookup.json() == expected[TOKEN]

    reloaded = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=reloaded), base_url="http://coordinator") as client:
        for index, (token, result) in enumerate(expected.items()):
            lookup = await client.post("/v1/timing/lookup", json={"taskId": "task-1"},
                                       headers={"Authorization": f"Bearer {token}"})
            assert lookup.status_code == 200
            assert lookup.json() == result
            repeated = await submit(client, "transcribe", f"repeat-{index}", token=token)
            assert repeated.status_code == 200
            assert repeated.json() == result
        assert (await client.post("/v1/timing/lookup", json={"taskId": "task-1"},
                                  headers={"Authorization": f"Bearer {'c' * 43}"})).status_code == 404
        assert (await draft(client, "unknown-capability", token="c" * 43)).status_code == 404
    await upstream.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("change", ["audio", "lane", "lane-order", "preprocessing", "preprocessing-default"])
async def test_changed_transcription_input_conflicts_inflight_and_cached(change: str) -> None:
    def backend(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    original = {**payload(), "options": {"preprocessing": "raw"}}
    changed = json.loads(json.dumps(original))
    changed_audio = None
    if change == "audio":
        changed_audio = wav_bytes()[:-2] + b"\x02\x01"
    elif change == "lane":
        changed["tracks"][0]["lane"] = "another-speaker"
    elif change == "lane-order":
        changed["tracks"].reverse()
    elif change == "preprocessing":
        changed["options"]["preprocessing"] = "afftdn"
    else:
        del changed["options"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        worker = await register(client)
        first = asyncio.create_task(submit(client, "transcribe", "original", request_payload=original))
        await wait_for_status(client, "original")
        lease = (await client.post("/v1/workers/lease", json=worker)).json()
        inflight = await asyncio.wait_for(submit(
            client, "transcribe", "changed-inflight", first=changed_audio, request_payload=changed,
        ), timeout=2)
        assert inflight.status_code == 409
        assert (await client.post(f"/v1/jobs/{lease['jobId']}/complete", json={
            **worker, "leaseToken": lease["leaseToken"], "result": timing_result(),
        })).status_code == 200
        assert (await first).status_code == 200
        cached = await submit(client, "transcribe", "changed-cached",
                              first=changed_audio, request_payload=changed)
        assert cached.status_code == 409
        repeated = await submit(client, "transcribe", "unchanged", request_payload=original)
        assert repeated.status_code == 200
        assert repeated.json() == {**timing_result(), "accessToken": TOKEN}
    await upstream.aclose()


@pytest.mark.anyio
async def test_legacy_task_only_cache_is_invalidated_before_retranscription(tmp_path: Path) -> None:
    legacy = tmp_path / f"{hashlib.sha256(b'task-1').hexdigest()}.json"
    legacy.write_text(json.dumps({
        "taskId": "task-1", "tokenDigest": hashlib.sha256(TOKEN.encode()).hexdigest(),
        "audioDigests": [hashlib.sha256(wav_bytes()).hexdigest()] * 2,
        "timing": timing_result(),
    }), encoding="utf-8")
    refreshed = timing_result()
    refreshed["tracks"][0]["tokens"][0]["text"] = "Обновлено"

    def backend(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=refreshed)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        lookup = await client.post("/v1/timing/lookup", json={"taskId": "task-1"},
                                   headers={"Authorization": f"Bearer {TOKEN}"})
        assert lookup.status_code == 404
        assert not legacy.exists()
        response = await submit(client, "transcribe", "fresh")
        assert response.status_code == 200
        assert response.json() == {**refreshed, "accessToken": TOKEN}
    await upstream.aclose()


@pytest.mark.anyio
async def test_contract_C_RELEASE_1_timing_cached_without_release_enforcement_is_recomputed_once_enforced() -> None:
    """contract C-RELEASE-1: cached timing the enforced release would reject is recomputed, not served."""
    unpunctuated = timing_result()
    for track in unpunctuated["tracks"]:
        del track["punctuationLabels"]
    responses = [unpunctuated, timing_result()]

    def backend(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/transcribe"
        return httpx.Response(200, json=responses.pop(0))

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    lenient = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=lenient), base_url="http://coordinator") as client:
        assert (await submit(client, "transcribe", "lenient")).status_code == 200
    enforced = create_app(settings(require_current_release=True), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=enforced), base_url="http://coordinator",
                                 headers={"X-Babel-Inference-Release": RELEASE_ID}) as client:
        response = await submit(client, "transcribe", "enforced")
        assert response.status_code == 200, response.text
        assert response.json() == {**timing_result(), "accessToken": TOKEN}
        lookup = await client.post("/v1/timing/lookup", json={"taskId": "task-1"},
                                   headers={"Authorization": f"Bearer {TOKEN}"})
        assert lookup.json() == response.json()
    assert responses == []
    await upstream.aclose()



@pytest.mark.anyio
async def test_official_service_precedes_idle_swarm_and_preserves_backend_queue_status() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    seen: list[tuple[httpx.Request, bytes]] = []

    async def backend(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "device": "cuda", "models": {"asr": {}}})
        if request.url.path.startswith("/v1/queue/"):
            assert request.headers["x-babel-inference-release"] == RELEASE_ID
            return httpx.Response(200, json={"requestId": "fallback", "status": "queued",
                                              "position": 2, "queuedCount": 2})
        seen.append((request, await request.aread()))
        started.set()
        await release.wait()
        return httpx.Response(200, json=timing_result("original-id"))

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        worker = await register(client)
        task = asyncio.create_task(submit(client, "transcribe", "fallback", task_id="original-id"))
        await asyncio.wait_for(started.wait(), timeout=2)
        try:
            assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
            assert (await client.get("/v1/queue/fallback")).json()["position"] == 2
            health = (await client.get("/health")).json()
            assert health["ok"] is True and health["device"] == "cuda"
            assert health["models"] == {"asr": {}} and health["swarm"]["jobs"] == 1
        finally:
            release.set()
        result = await task
        assert result.status_code == 200
        assert result.json() == {**timing_result("original-id"), "accessToken": TOKEN}
    assert len(seen) == 1
    assert seen[0][0].headers["x-babel-local-engine"] == "1"
    assert seen[0][0].headers["x-babel-request-id"] == "fallback"
    assert b'"original-id"' in seen[0][1]
    assert wav_bytes() in seen[0][1]
    await upstream.aclose()


@pytest.mark.anyio
async def test_official_draft_precedes_idle_swarm(monkeypatch) -> None:
    started, release = asyncio.Event(), asyncio.Event()
    calls = []
    clock = [time.monotonic()]
    monkeypatch.setattr(coordinator_module, "time",
                        SimpleNamespace(monotonic=lambda: clock[0], perf_counter=lambda: clock[0]))

    async def backend(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/v1/transcribe":
            clock[0] += 1.0
            return httpx.Response(200, json=timing_result())
        assert request.url.path == "/v1/draft"
        started.set()
        await release.wait()
        clock[0] += 1.0
        return httpx.Response(200, json=draft_result())

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(settings(), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            worker = await register(client)
            assert (await submit(client, "transcribe", "timing")).status_code == 200
            pending = asyncio.create_task(draft(client, "official-draft"))
            await asyncio.wait_for(started.wait(), timeout=2)
            try:
                assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
                assert not app.state.coordinator.waiting
            finally:
                release.set()
            assert (await pending).json() == draft_result()
            assert calls == ["/v1/transcribe", "/v1/draft"]
            scores = app.state.coordinator.backend_throughput["http://trusted"]
            assert set(scores) == {"transcribe", "draft"}
            assert all(rate > 0 for rate in scores.values())
            assert not app.state.coordinator.workers[worker["workerId"]].throughput


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["connect", "invalid-result", "unavailable", "throttled", "request-timeout", "stall"])
async def test_official_failure_allows_swarm_only_after_attempt(failure: str) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def backend(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        if failure == "connect":
            raise httpx.ConnectError("offline")
        if failure == "invalid-result":
            return httpx.Response(200, json={"bad": "result"})
        if failure == "stall":
            await asyncio.Event().wait()
        if failure in ("throttled", "request-timeout"):
            return httpx.Response(429 if failure == "throttled" else 408)
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(settings(queue_seconds=0.2, lease_seconds=0.3, request_timeout_seconds=1.2), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            worker = await register(client)
            pending = asyncio.create_task(submit(client, "transcribe", "official-failure"))
            await asyncio.wait_for(started.wait(), timeout=2)
            queued = asyncio.Event()
            queue_for_swarm = app.state.coordinator.queue_for_swarm

            def notify(job):
                queue_for_swarm(job)
                queued.set()

            app.state.coordinator.queue_for_swarm = notify
            try:
                assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
                release.set()
                await asyncio.wait_for(queued.wait(), timeout=2)
                assert not app.state.coordinator.backend_throughput
                lease_response = await client.post("/v1/workers/lease", json=worker)
                assert lease_response.status_code == 200
                leased = lease_response.json()
                assert (await client.post(f"/v1/jobs/{leased['jobId']}/complete", json={
                    **worker, "leaseToken": leased["leaseToken"], "result": timing_result(),
                })).status_code == 200
                assert (await pending).status_code == 200
            finally:
                release.set()
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize("operation", ["transcribe", "draft"])
async def test_stalled_official_leaves_time_for_next_official(operation):
    attempts = []

    async def backend(request):
        if operation == "draft" and request.url.path == "/v1/transcribe":
            return httpx.Response(200, json=timing_result())
        attempts.append(request.url.host)
        if request.url.host == "stalled":
            await asyncio.Event().wait()
        return httpx.Response(200, json=draft_result() if operation == "draft" else timing_result())

    config = CoordinatorSettings(backend_urls=("http://stalled", "http://healthy"), cache_dir=CACHE_ROOT,
                                 queue_seconds=0.2, lease_seconds=0.3, request_timeout_seconds=1.2)
    async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
        app = create_app(config, client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            await register(client)
            if operation == "draft":
                assert (await submit(client, "transcribe", "prepare-timing")).status_code == 200
                response = await draft(client, "second-official")
                expected = draft_result()
            else:
                response = await submit(client, "transcribe", "second-official")
                expected = {**timing_result(), "accessToken": TOKEN}
            assert response.status_code == 200
            assert response.json() == expected
            assert attempts == ["stalled", "healthy"]


@pytest.mark.anyio
async def test_dead_primary_fails_over_and_preserves_trusted_validation_error() -> None:
    hosts: list[str] = []

    def backend(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        if request.url.host == "dead":
            raise httpx.ConnectError("connection refused")
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True, "device": "mps", "models": {}})
        return httpx.Response(422, json={"detail": "unsupported audio"})

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(CoordinatorSettings(
        backend_urls=("http://dead", "http://healthy"), max_track_bytes=4096,
        max_request_bytes=12_000, cache_dir=CACHE_ROOT,
    ), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        health = await client.get("/health")
        assert health.json()["device"] == "mps"
        response = await submit(client, "transcribe", "trusted-422")
        assert response.status_code == 422
        assert response.json() == {"detail": "unsupported audio"}
    assert hosts == ["dead", "healthy", "dead", "healthy"]
    await upstream.aclose()


@pytest.mark.anyio
async def test_inflight_limit_rejects_concurrent_upload_before_dispatch() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def backend(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        calls += 1
        started.set()
        await release.wait()
        return httpx.Response(200, json=timing_result())

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(max_inflight_requests=1), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        first = asyncio.create_task(submit(client, "transcribe", "admitted"))
        await asyncio.wait_for(started.wait(), timeout=2)
        try:
            rejected = await submit(client, "transcribe", "rejected")
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "5"
            assert (await client.get("/v1/queue/rejected")).status_code == 404
        finally:
            release.set()
        assert (await first).status_code == 200
    assert calls == 1
    await upstream.aclose()


@pytest.mark.anyio
async def test_invalid_result_and_worker_error_release_lease_after_official_failure() -> None:
    calls = 0

    def backend(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        calls += 1
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        worker = await register(client)
        for request_id, body, expected in (
            ("wrong-lanes", {"result": {**timing_result(), "taskId": "wrong"}}, 422),
            ("volunteer-error", {"error": "model unavailable"}, 200),
        ):
            task = asyncio.create_task(submit(client, "transcribe", request_id, task_id=request_id))
            await wait_for_status(client, request_id)
            lease = (await client.post("/v1/workers/lease", json=worker)).json()
            denied = await client.post(f"/v1/jobs/{lease['jobId']}/complete", json={
                **worker, "leaseToken": "wrong", **body,
            })
            assert denied.status_code == 403
            complete = await client.post(f"/v1/jobs/{lease['jobId']}/complete", json={
                **worker, "leaseToken": lease["leaseToken"], **body,
            })
            assert complete.status_code == expected
            assert not app.state.coordinator.workers[worker["workerId"]].throughput
            assert (await task).status_code == 503
        assert calls == 2
        assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
    await upstream.aclose()


@pytest.mark.anyio
async def test_lease_expiry_and_cancelled_request_release_audio_after_official_failure() -> None:
    calls = 0

    def backend(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path.startswith("/v1/queue/"):
            return httpx.Response(404)
        calls += 1
        return httpx.Response(503)

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(lease_seconds=0.02, queue_seconds=0.1), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        worker = await register(client)
        task = asyncio.create_task(submit(client, "transcribe", "expired", task_id="expired"))
        await wait_for_status(client, "expired")
        lease = (await client.post("/v1/workers/lease", json=worker)).json()
        assert (await task).status_code == 503
        assert calls == 1
        assert (await client.get(lease["audio"][0]["url"], headers={
            "Authorization": f"Bearer {lease['leaseToken']}"
        })).status_code == 404
        assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
        pending = asyncio.create_task(submit(client, "transcribe", "cancelled", task_id="cancelled"))
        await wait_for_status(client, "cancelled")
        path: Path = next(iter(app.state.coordinator.by_request_id["cancelled"].paths.values()))
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert not path.exists()
        assert (await client.get("/v1/queue/cancelled")).status_code == 404
        assert (await client.post("/v1/workers/lease", json=worker)).status_code == 204
    await upstream.aclose()


@pytest.mark.anyio
async def test_multipart_and_body_limits_prevent_dispatch() -> None:
    calls = 0

    def backend(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=draft_result())

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        assert (await submit(client, "transcribe", "stereo", first=b"not wav")).status_code == 422
        assert (await client.post("/v1/transcribe", content=b"", headers={
            "X-Babel-Local-Engine": "1", "Authorization": f"Bearer {TOKEN}",
            "Content-Length": "12001",
        })).status_code == 413
        assert (await client.post("/v1/transcribe", content=b"no-header")).status_code == 403
        assert (await client.post("/v1/workers/register", json={
            "modelBundleSchema": "unsupported", "protocolVersion": 3
        })).status_code == 422
        assert (await client.post("/v1/workers/register", json={
            "modelBundleSchema": "babel-browser-model-bundle-v3", "modelRelease": RELEASE_ID
        })).status_code == 422
        assert (await client.options("/v1/workers/register", headers={
            "Origin": "chrome-extension://abcdefghijklmnopabcdefghijklmnop",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type, authorization",
        })).headers["access-control-allow-origin"] == "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    assert calls == 0
    await upstream.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/v1/draft", "/v1/timing/lookup"])
async def test_contract_C_HTTP_1_public_task_json_bodies_use_the_json_limit_not_the_upload_limit(monkeypatch, path: str) -> None:
    """contract C-HTTP-1: public /v1/draft and /v1/timing/lookup JSON bodies are bounded by the JSON limit."""
    monkeypatch.setattr(coordinator_module, "WORKER_BODY_BYTES", 64)
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        response = await client.post(path, json={"taskId": "t" * 100},
                                     headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == 413
    await upstream.aclose()


@pytest.mark.anyio
async def test_contract_C_HTTP_1_oversized_worker_json_answers_413_not_a_parse_error(monkeypatch) -> None:
    """contract C-HTTP-1: an oversized JSON body answers 413, not a 400 parse error."""
    monkeypatch.setattr(coordinator_module, "WORKER_BODY_BYTES", 64)
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(503)))
    app = create_app(settings(), client=upstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        response = await client.post("/v1/workers/lease", json={"workerId": "w" * 100, "token": "t"})
        assert response.status_code == 413
        assert response.json() == {"detail": "request exceeds size limit"}
    await upstream.aclose()


def test_timing_cache_rotates_under_byte_limit_and_keeps_private_records(tmp_path: Path) -> None:
    cache = TimingCache(tmp_path / "timing", 4 * 1024**3)
    first = TranscriptionResponse.model_validate({**timing_result("first/path"), "accessToken": TOKEN})
    second = TranscriptionResponse.model_validate(timing_result("second/path"))
    digest = "1" * 64
    cache.put(first, TOKEN, digest)
    assert cache.get(first.taskId, OTHER_TOKEN) is None
    assert cache.get(first.taskId, TOKEN, "2" * 64) is None
    first_path = next(cache.directory.glob("*.json"))
    record = first_path.read_text(encoding="utf-8")
    assert f'"{TOKEN}"' not in record
    assert "accessToken" not in json.loads(record)["timing"]
    first_size = first_path.stat().st_size
    cache.max_bytes = first_size + first_size // 2
    cache.put(second, TOKEN, digest)
    assert cache.get(first.taskId, TOKEN) is None
    assert cache.get(second.taskId, TOKEN, digest) is not None
    assert TimingCache(tmp_path / "timing", cache.max_bytes).get(second.taskId, TOKEN) is not None


def test_timing_cache_eviction_keeps_the_record_just_written(tmp_path: Path) -> None:
    cache = TimingCache(tmp_path / "timing", 4 * 1024**3)
    first = TranscriptionResponse.model_validate(timing_result("first/path"))
    second = TranscriptionResponse.model_validate(timing_result("second/path"))
    digest = "1" * 64
    cache.put(first, TOKEN, digest)
    first_path = next(cache.directory.glob("*.json"))
    # Coarse timestamps or a clock step can give an older record an equal or later mtime.
    later = time.time_ns() + 3600 * 10**9
    os.utime(first_path, ns=(later, later))
    cache.max_bytes = first_path.stat().st_size * 3 // 2
    cache.put(second, TOKEN, digest)
    assert cache.get(second.taskId, TOKEN, digest) is not None
    assert cache.get(first.taskId, TOKEN) is None


def test_timing_cache_removes_interrupted_temporary_writes(tmp_path: Path) -> None:
    directory = tmp_path / "timing"
    directory.mkdir()
    # A write interrupted before os.replace leaves an uncounted .timing-* file forever.
    leftover = directory / ".timing-interrupted"
    leftover.write_bytes(b"{" * 4096)
    TimingCache(directory, 4 * 1024**3)
    assert not leftover.exists()


@pytest.mark.parametrize(("value", "expected"), [(" 1 ", True), ("0", False), ("true", None), ("on", None)])
def test_require_current_release_flag_is_strict(monkeypatch, value: str, expected: bool | None) -> None:
    # Anything but exactly "1" used to disable release enforcement silently.
    monkeypatch.setenv("COORDINATOR_REQUIRE_CURRENT_RELEASE", value)
    if expected is None:
        with pytest.raises(ValueError, match="COORDINATOR_REQUIRE_CURRENT_RELEASE"):
            CoordinatorSettings.from_env()
    else:
        assert CoordinatorSettings.from_env().require_current_release is expected
