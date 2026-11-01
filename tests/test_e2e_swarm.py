import asyncio
from contextlib import asynccontextmanager
import json
import struct

import httpx
import pytest

from l0_draft_engine.coordinator import CoordinatorSettings, create_app
from l0_draft_engine.e2e_swarm import E2EModel
from l0_draft_engine.inference_release import RELEASE_ID, RELEASE_HEADERS

MODEL = E2EModel(protocol="babel-shared-e2e-webgpu-v1", release="replacement-test",
    checkpointSha256="1" * 64, graphSha256="2" * 64, sidecarSha256="3" * 64,
    frontendSha256="4" * 64, segmentationSha256="5" * 64, decoderSha256="6" * 64)
OWNER = "o" * 43
HEADERS = {"X-Babel-E2E-Release": MODEL.release, "Authorization": f"Bearer {OWNER}"}
REGISTRATION = {"modelBundleSchema": "babel-browser-model-bundle-v3", "protocolVersion": 3,
                "modelRelease": RELEASE_ID, "operations": ["e2e-transcribe", "e2e-draft"],
                "e2eModel": MODEL.model_dump(), "maxLeaseBytes": 16 * 1024 * 1024}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def wav():
    data = b"\x00\x10" * 1600
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(data)) + data


def timing(task="task"):
    return {"taskId": task, "tracks": [{"lane": "speaker", "sampleRate": 16000, "pcmSha256": "a" * 64,
        "tokens": [{"id": "word", "text": "да", "startSeconds": 0, "endSeconds": .1}],
        "segments": [{"id": "row", "startSeconds": 0, "endSeconds": .1, "startSample": 0,
                      "endSample": 1600, "sampleRate": 16000}],
        "e2e": {"releaseId": MODEL.release, "graphSha256": MODEL.graphSha256,
                "decodeConfigSha256": MODEL.decoderSha256, "pipeline": "shared-encoder-learned-rows-v1",
                "segments": [{"chunks": []}]}}], "summary": {"taskId": task}, "models": {
        "release": MODEL.release, "execution": {"provider": "webgpu", "observedNeuralCpuFallback": False,
            "model": MODEL.model_dump(exclude={"protocol", "release", "decoderSha256"})},
        "e2e": {"audio": "original", "llm": False}}}


@asynccontextmanager
async def environment(tmp_path, handler=None, queue_seconds=60, **changes):
    def unavailable(request):
        assert request.url.path == "/v1/e2e/capabilities", "incompatible service received an upload"
        return httpx.Response(502)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler or unavailable)) as upstream:
        # Volunteer requests run in-process on the test's own task, and a lease that expires mid-download
        # makes the coordinator cancel that task. Queue and lease budgets therefore sit far beyond a loaded
        # host (a 2s lease was reached); only tests about a never-leased queue shorten queue_seconds.
        app = create_app(CoordinatorSettings(backend_urls=("http://legacy",), e2e_backend_urls=("http://official",),
            e2e_model=MODEL, cache_dir=tmp_path, require_current_release=True,
            max_track_bytes=4096, max_request_bytes=12000, queue_seconds=queue_seconds,
            **{"lease_seconds": 60, "request_timeout_seconds": 180, **changes}), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            yield app, client


async def register(client, body=None):
    response = await client.post("/v1/workers/register", json=body or REGISTRATION, headers=RELEASE_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


async def upload(client, task="task", token=OWNER):
    return await client.post("/v1/e2e/transcribe", headers={**HEADERS, "Authorization": f"Bearer {token}"},
        data={"payload": json.dumps({"taskId": task, "tracks": [{"lane": "speaker", "fieldName": "audio:1"}]})},
        files={"audio:1": ("source.wav", wav(), "audio/wav")})


async def next_lease(client, credentials):
    for _ in range(100):
        response = await client.post("/v1/workers/lease", json=credentials, headers=RELEASE_HEADERS)
        if response.status_code == 200:
            return response.json()
        assert response.status_code == 204, response.text
        await asyncio.sleep(.005)
    raise AssertionError("replacement was never leased")


@pytest.mark.anyio
async def test_advertisement_requires_supported_model_and_both_operations(tmp_path):
    async with environment(tmp_path) as (_, client):
        for mutation in ({"operations": ["e2e-transcribe"]}, {"e2eModel": None}):
            response = await client.post("/v1/workers/register", json={**REGISTRATION, **mutation}, headers=RELEASE_HEADERS)
            assert response.status_code == 422
        different = {**REGISTRATION, "e2eModel": {**MODEL.model_dump(), "graphSha256": "9" * 64}}
        response = await client.post("/v1/workers/register", json=different, headers=RELEASE_HEADERS)
        assert response.status_code == 426
        assert (await client.get("/v1/e2e/capabilities")).status_code == 503
        await register(client)
        response = await client.get("/v1/e2e/capabilities")
        assert response.status_code == 200
        assert response.json()["release"] == MODEL.release


@pytest.mark.anyio
async def test_unavailable_official_falls_back_without_upload_to_legacy_and_keeps_owner_isolation(tmp_path):
    async with environment(tmp_path) as (app, client):
        legacy = await register(client, {key: value for key, value in REGISTRATION.items() if key not in ("operations", "e2eModel")})
        replacement = await register(client)
        pending = asyncio.create_task(upload(client))
        try:
            lease = await next_lease(client, replacement)
            assert lease["operation"] == "e2e-transcribe"
            assert lease["payload"]["tracks"][0]["bytes"] == len(wav())
            assert (await client.post("/v1/workers/lease", json=legacy, headers=RELEASE_HEADERS)).status_code == 204
            assert (await client.get(lease["audio"][0]["url"], headers=RELEASE_HEADERS)).status_code == 401
            audio = await client.get(lease["audio"][0]["url"], headers={**RELEASE_HEADERS, "Authorization": "Bearer " + lease["leaseToken"]})
            assert audio.content == wav()
            completed = await client.post(f"/v1/jobs/{lease['jobId']}/complete", headers=RELEASE_HEADERS,
                json={**replacement, "leaseToken": lease["leaseToken"], "result": timing()})
            assert completed.status_code == 200, completed.text
            response = await pending
            assert response.status_code == 200, response.text
            assert response.json()["tracks"][0]["e2e"]["graphSha256"] == MODEL.graphSha256
            assert response.json()["accessToken"] == OWNER
            assert (await client.post("/v1/e2e/timing/lookup", headers={**HEADERS, "Authorization": "Bearer " + "z" * 43}, json={"taskId": "task"})).status_code == 404
            assert not app.state.coordinator.jobs
            # Cache survives the HTTP operation without another donor execution.
            assert (await upload(client)).status_code == 200
        finally:
            if not pending.done(): pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
async def test_worker_cannot_complete_another_task_or_model(tmp_path):
    async with environment(tmp_path) as (app, client):
        credentials = await register(client)
        pending = asyncio.create_task(upload(client))
        try:
            lease = await next_lease(client, credentials)
            invalid = timing("other-task")
            response = await client.post(f"/v1/jobs/{lease['jobId']}/complete", headers=RELEASE_HEADERS,
                json={**credentials, "leaseToken": lease["leaseToken"], "result": invalid})
            assert response.status_code == 422
            assert (await pending).status_code == 503
            assert (await client.post("/v1/e2e/timing/lookup", headers=HEADERS, json={"taskId": "task"})).status_code == 404
        finally:
            if not pending.done(): pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
async def test_healthy_compatible_official_wins_over_idle_donor(tmp_path):
    calls = []
    def official(request):
        calls.append(request.url.path)
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability())
        assert request.url.path.endswith("transcribe")
        return httpx.Response(200, json=timing())
    async with environment(tmp_path, official) as (_, client):
        donor = await register(client)
        response = await upload(client)
        assert response.status_code == 200, response.text
        assert calls == ["/v1/e2e/capabilities", "/v1/e2e/transcribe"]
        assert (await client.post("/v1/workers/lease", json=donor, headers=RELEASE_HEADERS)).status_code == 204


@pytest.mark.anyio
async def test_uncertain_official_post_is_not_replayed_on_donor(tmp_path):
    def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability())
        if request.url.path.endswith("lookup"):
            return httpx.Response(404)
        raise httpx.ReadTimeout("response lost after admission", request=request)
    async with environment(tmp_path, official) as (_, client):
        donor = await register(client)
        response = await upload(client)
        assert response.status_code == 503
        assert "uncertain" in response.json()["detail"]
        assert (await client.post("/v1/workers/lease", json=donor, headers=RELEASE_HEADERS)).status_code == 204


@pytest.mark.anyio
async def test_duplicate_upload_outliving_its_wait_answers_503(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()
    async def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability())
        if request.url.path.endswith("transcribe"):
            started.set()
        await release.wait()  # The admitted POST stalls, then its reconciliation lookup outlives the deadline.
        return httpx.Response(404)
    async with environment(tmp_path, official, queue_seconds=.1, lease_seconds=.1,
                           request_timeout_seconds=.5) as (_, client):
        first = asyncio.create_task(upload(client))
        try:
            await asyncio.wait_for(started.wait(), 5)
            duplicate = await upload(client)
            assert duplicate.status_code == 503, duplicate.text
        finally:
            release.set()
            assert (await first).status_code == 503


@pytest.mark.anyio
async def test_timing_beyond_cache_capacity_answers_503(tmp_path):
    def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability())
        return httpx.Response(200, json=timing())
    async with environment(tmp_path, official, cache_max_bytes=64) as (_, client):
        response = await upload(client)
        assert response.status_code == 503, response.text


@pytest.mark.anyio
async def test_release_is_checked_before_audio_is_parsed(tmp_path):
    async with environment(tmp_path) as (_, client):
        response = await client.post("/v1/e2e/transcribe", content=b"not multipart", headers={**HEADERS, "X-Babel-E2E-Release": "old"})
        assert response.status_code == 426


@pytest.mark.anyio
async def test_draft_leases_use_owner_bound_timing_without_audio_or_owner_token(tmp_path):
    async with environment(tmp_path) as (_, client):
        donor = await register(client)
        pending = asyncio.create_task(upload(client))
        lease = await next_lease(client, donor)
        completed = await client.post(f"/v1/jobs/{lease['jobId']}/complete", headers=RELEASE_HEADERS,
            json={**donor, "leaseToken": lease["leaseToken"], "result": timing()})
        assert completed.status_code == 200
        assert (await pending).status_code == 200
        pending = asyncio.create_task(client.post("/v1/e2e/draft", headers=HEADERS, json={"taskId": "task"}))
        try:
            lease = await next_lease(client, donor)
            assert lease["operation"] == "e2e-draft"
            assert lease["audio"] == []
            assert "accessToken" not in lease["payload"]["timing"]
            assert OWNER not in json.dumps(lease)
            result = {"rows": [{"id": "row", "lane": "speaker", "startSeconds": 0, "endSeconds": .1, "text": "Да."}],
                      "summary": {"taskId": "task"}, "models": timing()["models"]}
            completed = await client.post(f"/v1/jobs/{lease['jobId']}/complete", headers=RELEASE_HEADERS,
                json={**donor, "leaseToken": lease["leaseToken"], "result": result})
            assert completed.status_code == 200, completed.text
            response = await pending
            assert response.status_code == 200, response.text
            assert response.json()["rows"][0]["id"] == "row"
        finally:
            if not pending.done(): pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [
    {"privateValidation": True}, {"ready": 1},
    {"neuralCpuFallback": 0}, {"llm": 0},
])
async def test_unadmitted_official_reports_never_receive_original_audio(tmp_path, invalid):
    def official(request):
        assert request.url.path.endswith("/capabilities"), "unadmitted host received Original audio"
        return httpx.Response(200, json={**MODEL.capability(), **invalid})
    async with environment(tmp_path, official, queue_seconds=1) as (_, client):
        assert (await client.get("/v1/e2e/capabilities")).status_code == 503
        assert (await upload(client)).status_code == 503
