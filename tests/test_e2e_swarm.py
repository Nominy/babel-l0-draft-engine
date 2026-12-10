import asyncio
from contextlib import asynccontextmanager
import copy
import json
import struct

import httpx
from pydantic import ValidationError
import pytest

from l0_draft_engine.coordinator import CoordinatorSettings, create_app
from l0_draft_engine.e2e_swarm import E2EModel, E2ETrackSpec, E2EUpload, LegacyE2EModel, LlmTextDecoder, input_identity
from l0_draft_engine.inference_release import RELEASE_ID, RELEASE_HEADERS

LLM = LlmTextDecoder(textDecoderSha256="7" * 64, graphSha256="8" * 64, externalDataSha256="9" * 64,
                     textAssetsSha256="a" * 64, vocabSha256="b" * 64)
MODEL = E2EModel(protocol="babel-e2e-swarm-model-v2", release="replacement-test",
    checkpointSha256="1" * 64, graphSha256="2" * 64, sidecarSha256="3" * 64,
    frontendSha256="4" * 64, segmentationSha256="5" * 64, llm=LLM)
OWNER = "o" * 43
HEADERS = {"X-Babel-E2E-Release": MODEL.release, "Authorization": f"Bearer {OWNER}"}
REGISTRATION = {"modelBundleSchema": "babel-browser-model-bundle-v3", "protocolVersion": 3,
                "modelRelease": RELEASE_ID, "operations": ["e2e-transcribe", "e2e-draft"],
                "e2eModel": MODEL.model_dump(), "maxLeaseBytes": 16 * 1024 * 1024}
TIMING_REGISTRATION = {**REGISTRATION, "operations": ["e2e-transcribe"], "e2eModel": MODEL.timing().model_dump()}
ENHANCEMENT_MODEL = {"id": "zipenhancer-v3-vocal-2026-12-10-r1", "sha256": "e" * 64,
                     "sourceGraphSha256": "36118dc88e6d8f3ade68f2f5920b600f99df2fcb78664a7871c585177fcf0d1b"}
# The v4g release of Gold < 0.4.2 donors, configured as the legacy timing-only release.
LEGACY = LegacyE2EModel(protocol="babel-shared-e2e-webgpu-v1", release="local-e2e-tag-v4g-2026-10-27-r1",
    checkpointSha256="c" * 64, graphSha256="d" * 64, sidecarSha256="e" * 64,
    frontendSha256="f" * 64, segmentationSha256="0" * 64, decoderSha256="6" * 64)
LEGACY_REGISTRATION = {**REGISTRATION, "e2eModel": LEGACY.model_dump()}  # both operations, as Gold 0.3.x sends
LEGACY_HEADERS = {**HEADERS, "X-Babel-E2E-Release": LEGACY.release}
# A CTC-text donor descriptor of a release this coordinator does not serve.
RETIRED_MODEL = {**LEGACY.model_dump(), "release": "local-e2e-tag-v4f-2026-10-27-r2"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def wav(sample=b"\x00\x10"):
    data = sample * 1600
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(data)) + data


# Each lane's own Original audio, and lane -> multipart field declarations.
AUDIO = {"speaker": wav(), "peer": wav(b"\x00\x20"), "third": wav(b"\x00\x30")}
SPEAKER = (("speaker", "audio:1"),)
BOTH = (("speaker", "audio:1"), ("peer", "audio:2"))
REORDERED = (("peer", "audio:1"), ("speaker", "audio:2"))


def timing(task="task"):
    return {"taskId": task, "tracks": [{"lane": "speaker", "sampleRate": 16000, "pcmSha256": "a" * 64,
        "tokens": [{"id": "word", "text": "да", "startSeconds": 0, "endSeconds": .1}],
        "segments": [{"id": "row", "startSeconds": 0, "endSeconds": .1, "startSample": 0,
                      "endSample": 1600, "sampleRate": 16000}],
        "e2e": {"releaseId": MODEL.release, "graphSha256": MODEL.graphSha256,
                "decodeConfigSha256": "ctc-constrained-best-path-v1", "pipeline": "shared-encoder-learned-rows-v1",
                "segments": [{"chunks": []}]}}], "summary": {"taskId": task}, "models": {
        "release": MODEL.release, "execution": {"provider": "webgpu", "observedNeuralCpuFallback": False,
            "model": MODEL.identity()},
        "e2e": {"audio": "original", "llm": False}}}


def legacy_timing(task="task"):
    value = timing(task)
    value["tracks"][0]["e2e"].update(releaseId=LEGACY.release, graphSha256=LEGACY.graphSha256,
                                     decodeConfigSha256=LEGACY.decoderSha256)
    value["models"]["release"] = LEGACY.release
    value["models"]["execution"]["model"] = LEGACY.identity()
    return value


def with_peer(value):
    """``value`` (timing or LLM row text) with a second lane, ``peer``, of other Original audio."""
    peer = copy.deepcopy(value["tracks"][0])
    peer.update(lane="peer", pcmSha256="c" * 64)
    peer["segments"][0]["id"] = "peer-row"
    for token in peer["tokens"]:
        token["id"] = "peer:" + token["id"]
    value["tracks"].append(peer)
    return value


# One LLM learned row with Babel markup, as Gold's draft-text pass records it: verbatim text plus timed word surfaces.
LLM_ROW = "Да, <EN>okay</EN> {{пауза}} хорошо."
LLM_WORDS = [("Да,", 0, .03), ("okay", .03, .06), ("хорошо.", .06, .1)]
CTC_ROW = "Да окей хорошо."  # CTC words of the same audio


def draft_text(task="task", runs=1):
    """LLM row text of the timed rows, as Gold's draft-text pass reports it."""
    value = timing(task)
    track = value["tracks"][0]
    track["tokens"] = [{"id": f"{task}:speaker:{index}", "text": word, "startSeconds": start, "endSeconds": end}
                       for index, (word, start, end) in enumerate(LLM_WORDS)]
    track["e2e"] = {**track["e2e"], "pipeline": "shared-encoder-learned-rows-llm-v1",
                    "decodeConfigSha256": LLM.textDecoderSha256,
                    "segments": [{"chunks": [{"text": LLM_ROW, "units": [{"text": word} for word, _, _ in LLM_WORDS]}]}]}
    value["models"] = {"release": MODEL.release,
        "execution": {"provider": "webgpu", "observedNeuralCpuFallback": False, "model": MODEL.identity(),
                      "textDecoder": {"provider": "webgpu", "declarationSha256": LLM.textDecoderSha256, "runs": runs}},
        "e2e": {"audio": "original", "llm": True, "textDecoder": {"sha256": LLM.textDecoderSha256}}}
    return value


def draft_result(text=None, row_text=LLM_ROW, end=.1):
    text = text or draft_text()
    return {"rows": [{"id": "row", "lane": "speaker", "startSeconds": 0, "endSeconds": end, "text": row_text}],
            "summary": {"taskId": "task"}, "models": text["models"], "draftText": text}


def both_lanes_draft_result():
    result = draft_result(with_peer(draft_text()))
    result["rows"].append({**result["rows"][0], "id": "peer-row", "lane": "peer"})
    return result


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
            cache_dir=tmp_path, require_current_release=True,
            max_track_bytes=4096, max_request_bytes=12000, queue_seconds=queue_seconds,
            **{"e2e_model": MODEL, "lease_seconds": 60, "request_timeout_seconds": 180, **changes}), client=upstream)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
            yield app, client


async def register(client, body=None):
    response = await client.post("/v1/workers/register", json=body or REGISTRATION, headers=RELEASE_HEADERS)
    assert response.status_code == 200, response.text
    return response.json()


def originals(task, lanes, **body):
    """A multipart Original audio upload declaring ``lanes`` as (lane, field) pairs, each with its own audio."""
    return {"data": {"payload": json.dumps({"taskId": task, **body, "tracks": [
                {"lane": lane, "fieldName": field} for lane, field in lanes]})},
            "files": {field: (f"{lane}.wav", AUDIO[lane], "audio/wav") for lane, field in lanes}}


async def upload(client, task="task", token=OWNER, release=MODEL.release, lanes=SPEAKER, **body):
    return await client.post("/v1/e2e/transcribe",
        headers={**HEADERS, "Authorization": f"Bearer {token}", "X-Babel-E2E-Release": release},
        **originals(task, lanes, **body))


def draft(client, **body):
    return client.post("/v1/e2e/draft", headers=HEADERS, json={"taskId": "task", "text": "llm", **body})


def draft_with_audio(client, lanes=SPEAKER):
    return client.post("/v1/e2e/draft", headers=HEADERS, **originals("task", lanes, text="llm"))


async def leased_audio(client, lease):
    return [(await client.get(audio["url"], headers={**RELEASE_HEADERS, "Authorization": "Bearer " + lease["leaseToken"]}))
            .content for audio in lease["audio"]]


def leased_lanes(lease):
    return [(track["lane"], track["fieldName"]) for track in lease["payload"]["tracks"]]


async def next_lease(client, credentials):
    for _ in range(100):
        response = await client.post("/v1/workers/lease", json=credentials, headers=RELEASE_HEADERS)
        if response.status_code == 200:
            return response.json()
        assert response.status_code == 204, response.text
        await asyncio.sleep(.005)
    raise AssertionError("replacement was never leased")


async def complete(client, worker, lease, result):
    return await client.post(f"/v1/jobs/{lease['jobId']}/complete", headers=RELEASE_HEADERS,
                             json={**worker, "leaseToken": lease["leaseToken"], "result": result})


async def timed(client, worker):
    """Time the task on ``worker`` (the owner's timing must exist before drafting)."""
    pending = asyncio.create_task(upload(client))
    lease = await next_lease(client, worker)
    assert lease["operation"] == "e2e-transcribe"
    assert (await complete(client, worker, lease, timing())).status_code == 200
    assert (await pending).status_code == 200


@asynccontextmanager
async def pending(request):
    task = asyncio.create_task(request)
    try:
        yield task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.anyio
async def test_registration_binds_drafting_to_the_proved_llm_decoder(tmp_path):
    async with environment(tmp_path) as (_, client):
        for mutation in (
            {"operations": ["e2e-transcribe"]},  # LLM proved but drafting withheld
            {"operations": ["e2e-transcribe", "e2e-draft"], "e2eModel": MODEL.timing().model_dump()},  # drafting without LLM
            {"e2eModel": None},
        ):
            response = await client.post("/v1/workers/register", json={**REGISTRATION, **mutation}, headers=RELEASE_HEADERS)
            assert response.status_code == 422, mutation
        for different in ({**MODEL.model_dump(), "graphSha256": "9" * 64},
                          {**MODEL.model_dump(), "llm": {**LLM.model_dump(), "graphSha256": "0" * 64}}):
            response = await client.post("/v1/workers/register", json={**REGISTRATION, "e2eModel": different},
                                         headers=RELEASE_HEADERS)
            assert response.status_code == 426
        assert (await client.get("/v1/e2e/capabilities")).status_code == 503
        await register(client)
        response = await client.get("/v1/e2e/capabilities")
        assert response.status_code == 200
        report = response.json()
        assert (report["release"], report["llm"]) == (MODEL.release, False)
        assert report["operations"] == {"e2e-transcribe": {"ready": True, "llm": False},
                                        "e2e-draft": {"ready": True, "llm": True, "textDecoder": LLM.model_dump()}}


def test_v4g_timing_identity_matches_the_previous_deployment_so_its_cached_timings_stay_valid():
    # The production v4g descriptor and the identity the l0-swarm-20261030-r4 coordinator computes for these inputs.
    v4g = LegacyE2EModel(protocol="babel-shared-e2e-webgpu-v1", release="local-e2e-tag-v4g-2026-10-27-r1",
        checkpointSha256="a994736d72867e40f3cafb7e1be9fa5d355cd45cd1a32d13d0d9fc5c8e119818",
        graphSha256="cbb3aaf88b3ec276dcfbced08c77f3491c145ed71f69a909c231638b48a8510d",
        sidecarSha256="9f3acf22bc4bef79796fc9d51e89b314912cb6f57e9a3e210c57d7eeba357e5e",
        frontendSha256="f8d0edd686005ff0b14f890422e659d00e9930bca4c8b90d633a07f8ccfb4d48",
        segmentationSha256="a590d8a4f52dcefd1141ce2c4902aedcb7c4807f29deb390cd6bd0a2b43f8f5c",
        decoderSha256="64ce6685f27432ba9873161afd2e8aadeee33e640a73f839c36cbc84d2577c9c")
    tracks = [E2ETrackSpec(lane="Спикер 1", fieldName="audio:1", sourceSha256="a" * 64, bytes=1234),
              E2ETrackSpec(lane="speaker-2", fieldName="audio:2", sourceSha256="b" * 64, bytes=4321)]
    assert input_identity("task-Ж", tracks, v4g) == "cdcf4c59f6ced436bda97acccf6371cc521c4644cfc99c307f6ff9cb7aa65d06"


@pytest.mark.anyio
async def test_contract_C_RELEASE_1_timing_cached_under_an_older_release_is_retimed_with_the_current_model(tmp_path):
    """contract C-RELEASE-1: timing cached under an older release is re-timed with the current model."""
    old = MODEL.model_copy(update={"release": "replacement-last-week"})
    old_timing = timing()
    old_timing["models"]["release"] = old_timing["tracks"][0]["e2e"]["releaseId"] = old.release
    async with environment(tmp_path, e2e_model=old) as (_, client):
        worker = await register(client, {**REGISTRATION, "e2eModel": old.model_dump()})
        async with pending(upload(client, release=old.release)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, old_timing)).status_code == 200
            assert (await request).status_code == 200
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        async with pending(upload(client)) as request:
            lease = await next_lease(client, worker)
            assert lease["payload"]["e2eModel"]["release"] == MODEL.release
            assert (await complete(client, worker, lease, timing())).status_code == 200
            assert (await request).json()["models"]["release"] == MODEL.release


@pytest.mark.anyio
async def test_three_speaker_original_lanes_are_leased_and_timed_under_their_own_fields_and_peer_rule(tmp_path):
    """Lanes 1..N travel as audio:1 … audio:N in request order, each with its own audio, and time as N tracks under
    the client's peer rule; without one, 3+ lanes are refused with the actionable message."""
    three = (("speaker", "audio:1"), ("peer", "audio:2"), ("third", "audio:3"))
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        for body in ({}, {"multiPeer": "nearest"}):
            refused = await upload(client, lanes=three, **body)
            assert refused.status_code == 422
        assert refused.status_code == 422 and not app.state.coordinator.jobs
        assert (await upload(client, lanes=three)).json()["detail"].startswith("This task has 3 speakers.")
        async with pending(upload(client, lanes=three, multiPeer="loudest")) as request:
            lease = await next_lease(client, worker)
            assert lease["payload"]["multiPeer"] == "loudest"
            assert leased_lanes(lease) == list(three)
            assert await leased_audio(client, lease) == [AUDIO["speaker"], AUDIO["peer"], AUDIO["third"]]
            result = with_peer(timing())
            third = copy.deepcopy(result["tracks"][1])
            third.update(lane="third", pcmSha256="d" * 64)
            third["segments"][0]["id"] = "third-row"
            for token in third["tokens"]:
                token["id"] = token["id"].replace("peer:", "third:")
            result["tracks"].append(third)
            assert (await complete(client, worker, lease, result)).status_code == 200
            response = await request
            assert response.status_code == 200, response.text
            assert [track["lane"] for track in response.json()["tracks"]] == ["speaker", "peer", "third"]
            assert response.json()["models"]["swarmMultiPeer"] == "loudest"


def test_peer_rule_keys_only_three_or_more_lanes():
    """One or two lanes drop any peer rule (their cache keys stay as before); 3+ lanes are keyed by it."""
    def specs(count):
        return [E2ETrackSpec(lane=f"lane-{index}", fieldName=f"audio:{index}", sourceSha256="a" * 64, bytes=100)
                for index in range(1, count + 1)]
    for count in (1, 2):
        assert input_identity("task", specs(count), MODEL, "loudest") == input_identity("task", specs(count), MODEL)
        assert E2EUpload.model_validate({"taskId": "task", "tracks": [{"lane": "a", "fieldName": "audio:1"}],
                                         "multiPeer": "silent"}).multiPeer is None
    keys = {mode: input_identity("task", specs(3), MODEL, mode) for mode in ("silent", "loudest")}
    assert len(set(keys.values())) == 2


def test_original_uploads_declare_one_to_eight_lanes_with_audio_fields():
    def body(fields):
        return {"taskId": "task", "tracks": [{"lane": f"lane-{index}", "fieldName": field}
                                             for index, field in enumerate(fields)]}
    assert len(E2EUpload.model_validate(body([f"audio:{index}" for index in range(1, 9)])).tracks) == 8
    for fields in ([f"audio:{index}" for index in range(1, 10)], ["audio:1", "audio:9"], ["audio:0"], ["audio:1", "audio:1"]):
        with pytest.raises(ValidationError):
            E2EUpload.model_validate(body(fields))


@pytest.mark.anyio
async def test_contract_C_SWARM_1_timing_only_worker_times_but_drafting_gets_typed_no_capacity(tmp_path):
    """contract C-SWARM-1: a timing-only (non-LLM) worker never drafts; drafting gets a typed no-capacity error."""
    async with environment(tmp_path) as (app, client):
        worker = await register(client, TIMING_REGISTRATION)
        report = (await client.get("/v1/e2e/capabilities")).json()
        assert report["operations"]["e2e-transcribe"]["ready"] is True
        assert report["operations"]["e2e-draft"]["ready"] is False
        await timed(client, worker)
        for request in (draft(client), draft_with_audio(client)):
            response = await request
            assert response.status_code == 503
            assert response.json()["code"] == "no-llm-drafting-capacity"
        assert not app.state.coordinator.jobs
        assert (await client.post("/v1/workers/lease", json=worker, headers=RELEASE_HEADERS)).status_code == 204


@pytest.mark.anyio
async def test_contract_C_V4G_1_v4g_donor_times_for_v4g_clients_only_and_never_drafts(tmp_path):
    """contract C-V4G-1: a v4g donor times for v4g clients only and never drafts."""
    async with environment(tmp_path, e2e_legacy_model=LEGACY) as (app, client):
        donor = await register(client, LEGACY_REGISTRATION)
        assert app.state.coordinator.workers[donor["workerId"]].operations == ("e2e-transcribe",)
        # Unpinned discovery (Gold < 0.4.2) describes the v4g timing those clients parse; every release is listed.
        report = (await client.get("/v1/e2e/capabilities")).json()
        assert (report["release"], report["llm"], report["resources"]) == (
            LEGACY.release, False, {"e2e/decoder.json": LEGACY.decoderSha256})
        assert report["releases"] == {
            LEGACY.release: {"e2e-transcribe": {"ready": True, "llm": False}, "e2e-draft": {"ready": False, "llm": True}},
            MODEL.release: MODEL.operations(timing=False, drafting=False)}
        assert (await client.get("/v1/e2e/capabilities", headers={"X-Babel-E2E-Release": MODEL.release})).status_code == 503
        async with pending(upload(client, release=LEGACY.release)) as request:
            lease = await next_lease(client, donor)
            assert lease["payload"]["e2eModel"] == LEGACY.model_dump()
            assert (await complete(client, donor, lease, legacy_timing())).status_code == 200
            assert (await request).json()["models"]["release"] == LEGACY.release
        assert (await client.post("/v1/e2e/timing/lookup", headers=LEGACY_HEADERS, json={"taskId": "task"})).status_code == 200
        for body in ({"taskId": "task"}, {"taskId": "task", "text": "llm"}):
            response = await client.post("/v1/e2e/draft", headers=LEGACY_HEADERS, json=body)
            assert response.status_code == 426
            assert response.json()["code"] == "llm-drafting-required"
        assert not app.state.coordinator.jobs
        assert (await client.post("/v1/workers/lease", json=donor, headers=RELEASE_HEADERS)).status_code == 204


@pytest.mark.anyio
async def test_contract_C_V4G_1_v4g_and_current_release_work_never_cross(tmp_path):
    """contract C-V4G-1: v4g and current-release work never cross."""
    async with environment(tmp_path, e2e_legacy_model=LEGACY) as (_, client):
        v4g = await register(client, LEGACY_REGISTRATION)
        current = await register(client)
        pinned = (await client.get("/v1/e2e/capabilities", headers={"X-Babel-E2E-Release": MODEL.release})).json()
        assert (pinned["release"], pinned["operations"]["e2e-draft"]["ready"]) == (MODEL.release, True)
        assert pinned["releases"][LEGACY.release]["e2e-transcribe"]["ready"] is True
        assert pinned["releases"][LEGACY.release]["e2e-draft"]["ready"] is False
        async with pending(upload(client)) as request:
            assert (await client.post("/v1/workers/lease", json=v4g, headers=RELEASE_HEADERS)).status_code == 204
            lease = await next_lease(client, current)
            assert (await complete(client, current, lease, timing())).status_code == 200
            assert (await request).status_code == 200
        async with pending(upload(client, task="other", release=LEGACY.release)) as request:
            assert (await client.post("/v1/workers/lease", json=current, headers=RELEASE_HEADERS)).status_code == 204
            lease = await next_lease(client, v4g)
            # A v4g result can never pass as current-release timing, nor current timing as v4g.
            assert (await complete(client, v4g, lease, timing("other"))).status_code == 422
            assert (await request).status_code == 503


@pytest.mark.anyio
async def test_unserved_ctc_donor_keeps_enhancement_but_never_times_or_drafts(tmp_path):
    async with environment(tmp_path, queue_seconds=.2, e2e_legacy_model=LEGACY) as (app, client):
        retired_only = {**REGISTRATION, "e2eModel": RETIRED_MODEL}
        response = await client.post("/v1/workers/register", json=retired_only, headers=RELEASE_HEADERS)
        assert response.status_code == 426
        donor = await register(client, {**retired_only, "operations": ["enhance", "e2e-transcribe", "e2e-draft"],
                                        "enhancementModel": ENHANCEMENT_MODEL})
        assert app.state.coordinator.workers[donor["workerId"]].operations == ("enhance",)
        assert (await client.get("/v1/e2e/capabilities")).status_code == 503
        async with pending(upload(client)) as request:
            await asyncio.sleep(.05)
            assert (await client.post("/v1/workers/lease", json=donor, headers=RELEASE_HEADERS)).status_code == 204
            assert (await request).status_code == 503


@pytest.mark.anyio
async def test_contract_C_SWARM_1_draft_request_without_llm_opt_in_is_refused_with_a_typed_error(tmp_path):
    """contract C-SWARM-1: a draft request without the LLM opt-in is refused with a typed error."""
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        await timed(client, worker)
        response = await client.post("/v1/e2e/draft", headers=HEADERS, json={"taskId": "task"})
        assert response.status_code == 426
        assert response.json()["code"] == "llm-drafting-required"
        assert not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_llm_draft_leases_original_audio_then_renders_later_drafts_from_cached_llm_text(tmp_path):
    async with environment(tmp_path) as (_, client):
        timer = await register(client, TIMING_REGISTRATION)
        await timed(client, timer)
        llm = await register(client)
        response = await draft(client)
        assert response.status_code == 428
        assert response.json()["code"] == "original-audio-required"
        async with pending(draft_with_audio(client)) as request:
            assert (await client.post("/v1/workers/lease", json=timer, headers=RELEASE_HEADERS)).status_code == 204
            lease = await next_lease(client, llm)
            assert lease["operation"] == "e2e-draft"
            assert "draftText" not in lease["payload"]
            assert "accessToken" not in lease["payload"]["timing"]
            assert OWNER not in json.dumps(lease)
            audio = await client.get(lease["audio"][0]["url"],
                                     headers={**RELEASE_HEADERS, "Authorization": "Bearer " + lease["leaseToken"]})
            assert audio.content == wav()
            assert (await complete(client, llm, lease, draft_result())).status_code == 200
            response = await request
            assert response.status_code == 200, response.text
            assert response.json()["rows"][0]["text"] == LLM_ROW
            assert response.json()["models"]["e2e"]["llm"] is True
            assert "draftText" not in response.json()
        row = {"rowId": "row", "speakerKey": "speaker", "startSeconds": 0, "endSeconds": .1, "text": "", "index": 0}
        async with pending(draft(client, options={"preserveRows": [row]})) as request:
            lease = await next_lease(client, llm)
            assert lease["audio"] == []
            assert lease["payload"]["draftText"]["tracks"][0]["e2e"]["pipeline"] == "shared-encoder-learned-rows-llm-v1"
            changed = draft_text()
            changed["tracks"][0]["tokens"][0]["text"] = "нет"
            assert (await complete(client, llm, lease, draft_result(changed))).status_code == 422
            assert (await request).status_code == 503
        async with pending(draft(client)) as request:
            lease = await next_lease(client, llm)
            assert (await complete(client, llm, lease, draft_result())).status_code == 200
            assert (await request).status_code == 200


def without_llm_evidence(text):
    text["models"]["e2e"]["llm"] = False


def other_decoder(text):
    text["models"]["execution"]["textDecoder"]["declarationSha256"] = "0" * 64


def ctc_rows(text):
    text["tracks"][0]["e2e"]["pipeline"] = "shared-encoder-learned-rows-v1"


def other_audio(text):
    text["tracks"][0]["pcmSha256"] = "b" * 64


def decoder_never_ran(text):
    text["models"]["execution"]["textDecoder"]["runs"] = 0


@pytest.mark.anyio
@pytest.mark.parametrize("tamper", [without_llm_evidence, other_decoder, ctc_rows, other_audio, decoder_never_ran])
async def test_contract_C_SWARM_1_drafts_without_llm_text_of_the_timed_audio_are_rejected(tmp_path, tamper):
    """contract C-SWARM-1: drafts lacking LLM text of the timed audio are rejected."""
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        await timed(client, worker)
        async with pending(draft_with_audio(client)) as request:
            lease = await next_lease(client, worker)
            text = draft_text()
            tamper(text)
            assert (await complete(client, worker, lease, draft_result(text))).status_code == 422
            assert (await request).status_code == 503
        assert (await draft(client)).json()["code"] == "original-audio-required"


@pytest.mark.anyio
async def test_contract_C_LANES_1_draft_resend_with_a_lane_the_timing_lacked_drafts_the_timed_lane_with_its_own_audio(tmp_path):
    """contract C-LANES-1: a re-send with a lane the timing lacked drafts the timed lane with its own audio."""
    # Timed while only one speaker's audio was captured; the 428 re-send has both and numbers its fields anew.
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        await timed(client, worker)
        assert (await draft(client)).json()["code"] == "original-audio-required"
        async with pending(draft_with_audio(client, lanes=REORDERED)) as request:
            lease = await next_lease(client, worker)
            assert leased_lanes(lease) == list(SPEAKER)
            assert await leased_audio(client, lease) == [AUDIO["speaker"]]
            # The draft stays bound to the timing's PCM: the peer's (or any other) audio never passes.
            text = draft_text()
            other_audio(text)
            assert (await complete(client, worker, lease, draft_result(text))).status_code == 422
            assert (await request).status_code == 503
        async with pending(draft_with_audio(client, lanes=REORDERED)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, draft_result())).status_code == 200
            response = await request
            assert response.status_code == 200, response.text
            assert [row["lane"] for row in response.json()["rows"]] == ["speaker"]
        assert not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_contract_C_LANES_1_two_workers_with_different_caches_render_the_resend_on_the_timing_lanes(tmp_path):
    """contract C-LANES-1: a re-send drafted on a second worker whose cache differs still succeeds on the timing's lanes."""
    # Worker A timed while only the speaker was captured; the client's re-send carries both lanes (its cache differs
    # from A's). The draft lease goes to worker B, which never saw A's input, and must still render the timed lane.
    async with environment(tmp_path) as (app, client):
        timer = await register(client, TIMING_REGISTRATION)
        await timed(client, timer)
        drafter = await register(client)
        async with pending(draft_with_audio(client, lanes=REORDERED)) as request:
            lease = await next_lease(client, drafter)
            assert lease["operation"] == "e2e-draft"
            assert leased_lanes(lease) == list(SPEAKER)
            assert await leased_audio(client, lease) == [AUDIO["speaker"]]
            assert (await complete(client, drafter, lease, draft_result())).status_code == 200
            response = await request
            assert response.status_code == 200, response.text
            assert [row["lane"] for row in response.json()["rows"]] == ["speaker"]
        async with pending(draft(client)) as request:  # later drafts render from the cached LLM text
            lease = await next_lease(client, drafter)
            assert lease["audio"] == []
            assert (await complete(client, drafter, lease, draft_result())).status_code == 200
            assert (await request).status_code == 200
        assert not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_contract_C_LANES_1_draft_resend_in_another_field_order_is_leased_in_the_timing_order(tmp_path):
    """contract C-LANES-1: a re-send in another field order is leased in the timing's lane order."""
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        async with pending(upload(client, lanes=BOTH)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, with_peer(timing()))).status_code == 200
            assert (await request).status_code == 200
        async with pending(draft_with_audio(client, lanes=REORDERED)) as request:
            lease = await next_lease(client, worker)
            assert leased_lanes(lease) == list(BOTH)
            assert await leased_audio(client, lease) == [AUDIO["speaker"], AUDIO["peer"]]
            swapped = both_lanes_draft_result()
            for track, digest in zip(swapped["draftText"]["tracks"], ("c" * 64, "a" * 64)):
                track["pcmSha256"] = digest
            assert (await complete(client, worker, lease, swapped)).status_code == 422
            assert (await request).status_code == 503
        async with pending(draft_with_audio(client, lanes=REORDERED)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, both_lanes_draft_result())).status_code == 200
            response = await request
            assert response.status_code == 200, response.text
            assert [row["lane"] for row in response.json()["rows"]] == ["speaker", "peer"]


@pytest.mark.anyio
async def test_contract_C_LANES_2_draft_resend_missing_a_timed_lane_is_refused_with_a_typed_conflict(tmp_path):
    """contract C-LANES-2: a re-send missing a timed lane is refused with a typed 409 conflict."""
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        async with pending(upload(client, lanes=BOTH)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, with_peer(timing()))).status_code == 200
            assert (await request).status_code == 200
        for lanes in (SPEAKER, (("peer", "audio:1"),)):
            response = await draft_with_audio(client, lanes=lanes)
            assert response.status_code == 409
            body = response.json()
            assert body["code"] == "original-audio-lane-missing"
            missing = "'peer'" if lanes == SPEAKER else "'speaker'"
            assert body["detail"].endswith(f"lacks {missing}. Play the task audio so every timed speaker is captured, "
                                           "then draft again.")
        assert not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_contract_C_LANES_3_owner_retimes_changed_original_input_replacing_the_cached_timing(tmp_path):
    """contract C-LANES-3: the owner re-times changed Original input; other owners' timings are untouched."""
    async with environment(tmp_path) as (app, client):
        worker = await register(client)
        await timed(client, worker)
        # The peer's audio has since been captured: the same owner re-times the task with both lanes.
        async with pending(upload(client, lanes=BOTH)) as request:
            lease = await next_lease(client, worker)
            assert (lease["operation"], leased_lanes(lease)) == ("e2e-transcribe", list(BOTH))
            assert (await complete(client, worker, lease, with_peer(timing()))).status_code == 200
            assert (await request).status_code == 200
        lookup = await client.post("/v1/e2e/timing/lookup", headers=HEADERS, json={"taskId": "task"})
        assert [track["lane"] for track in lookup.json()["tracks"]] == ["speaker", "peer"]
        assert (await upload(client, lanes=BOTH)).status_code == 200  # same input: the replacement is cached
        assert not app.state.coordinator.jobs
        # Another owner's timing of the same task is untouched by this owner's re-timing.
        assert (await client.post("/v1/e2e/timing/lookup", headers={**HEADERS, "Authorization": "Bearer " + "z" * 43},
                                  json={"taskId": "task"})).status_code == 404
        async with pending(draft_with_audio(client, lanes=BOTH)) as request:
            lease = await next_lease(client, worker)
            assert leased_lanes(lease) == list(BOTH)
            assert (await complete(client, worker, lease, both_lanes_draft_result())).status_code == 200
            assert (await request).status_code == 200


@pytest.mark.anyio
async def test_draft_rows_must_be_the_llm_learned_rows(tmp_path):
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        await timed(client, worker)
        async with pending(draft_with_audio(client)) as request:
            lease = await next_lease(client, worker)
            result = draft_result()
            result["rows"][0]["id"] = "ctc-row"
            assert (await complete(client, worker, lease, result)).status_code == 422
            assert (await request).status_code == 503


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["full", "render-only", "preserved"])
async def test_llm_evidence_with_ctc_row_text_is_rejected(tmp_path, kind):
    # Valid LLM evidence and unchanged LLM row text, but the rows carry CTC words.
    interval = {"rowId": "row", "speakerKey": "speaker", "startSeconds": 0, "endSeconds": .05, "text": "", "index": 0}
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        await timed(client, worker)
        if kind != "full":
            async with pending(draft_with_audio(client)) as request:
                lease = await next_lease(client, worker)
                assert (await complete(client, worker, lease, draft_result())).status_code == 200
                assert (await request).status_code == 200
        call = (draft_with_audio(client) if kind == "full" else
                draft(client, **({"options": {"preserveRows": [interval]}} if kind == "preserved" else {})))
        async with pending(call) as request:
            lease = await next_lease(client, worker)
            assert ("draftText" in lease["payload"]) is (kind != "full")
            result = draft_result(row_text=CTC_ROW, end=.05 if kind == "preserved" else .1)
            assert (await complete(client, worker, lease, result)).status_code == 422
            assert (await request).status_code == 503


@pytest.mark.anyio
async def test_preserved_interval_renders_its_llm_words_with_balanced_markup(tmp_path):
    interval = {"rowId": "row", "speakerKey": "speaker", "startSeconds": 0, "endSeconds": .05, "text": "", "index": 0}
    async with environment(tmp_path) as (_, client):
        worker = await register(client)
        await timed(client, worker)
        async with pending(draft_with_audio(client)) as request:
            lease = await next_lease(client, worker)
            assert (await complete(client, worker, lease, draft_result())).status_code == 200
            assert (await request).status_code == 200
        # Midpoints 0.015 and 0.045 fall in [0, 0.05): Gold renders those two words verbatim with their angle pair.
        async with pending(draft(client, options={"preserveRows": [interval]})) as request:
            lease = await next_lease(client, worker)
            result = draft_result(row_text="Да, <EN>okay</EN>", end=.05)
            assert (await complete(client, worker, lease, result)).status_code == 200
            assert (await request).json()["rows"][0]["text"] == "Да, <EN>okay</EN>"


@pytest.mark.anyio
async def test_official_timing_backend_keeps_provenance_while_operations_report_swarm_drafting(tmp_path):
    def official(request):
        assert request.url.path.endswith("capabilities")
        return httpx.Response(200, json={**MODEL.capability(drafting=False), "applicationSourceSha256": "c" * 64})
    async with environment(tmp_path, official) as (_, client):
        report = (await client.get("/v1/e2e/capabilities")).json()
        assert report["applicationSourceSha256"] == "c" * 64
        assert report["operations"]["e2e-draft"]["ready"] is False
        await register(client)
        assert (await client.get("/v1/e2e/capabilities")).json()["operations"]["e2e-draft"]["ready"] is True


@pytest.mark.anyio
async def test_official_lane_limit_refusal_reaches_the_owner_unchanged_without_another_attempt(tmp_path):
    """An official backend's 422 (more speakers than the timing model reads) is the owner's answer: no swarm retry."""
    detail = ("This task has 3 speakers. Gold’s timestamp model works with at most 2 speakers per task, "
              "so timestamps and Draft aren’t available for this task.")
    uploads = []

    def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability(drafting=False))
        uploads.append(request.url.path)
        return httpx.Response(422, json={"detail": detail})
    three = (("speaker", "audio:1"), ("peer", "audio:2"), ("third", "audio:3"))
    async with environment(tmp_path, official) as (app, client):
        worker = await register(client)
        response = await upload(client, lanes=three, multiPeer="silent")
        assert (response.status_code, response.json()) == (422, {"detail": detail})
        assert uploads == ["/v1/e2e/transcribe"]
        assert (await client.post("/v1/workers/lease", json=worker, headers=RELEASE_HEADERS)).status_code == 204
        assert not app.state.coordinator.jobs


@pytest.mark.anyio
async def test_unavailable_official_falls_back_without_upload_to_legacy_and_keeps_owner_isolation(tmp_path):
    async with environment(tmp_path) as (app, client):
        legacy = await register(client, {key: value for key, value in REGISTRATION.items() if key not in ("operations", "e2eModel")})
        replacement = await register(client)
        async with pending(upload(client)) as request:
            lease = await next_lease(client, replacement)
            assert lease["operation"] == "e2e-transcribe"
            assert lease["payload"]["tracks"][0]["bytes"] == len(wav())
            assert (await client.post("/v1/workers/lease", json=legacy, headers=RELEASE_HEADERS)).status_code == 204
            assert (await client.get(lease["audio"][0]["url"], headers=RELEASE_HEADERS)).status_code == 401
            audio = await client.get(lease["audio"][0]["url"], headers={**RELEASE_HEADERS, "Authorization": "Bearer " + lease["leaseToken"]})
            assert audio.content == wav()
            completed = await complete(client, replacement, lease, timing())
            assert completed.status_code == 200, completed.text
            response = await request
            assert response.status_code == 200, response.text
            assert response.json()["tracks"][0]["e2e"]["graphSha256"] == MODEL.graphSha256
            assert response.json()["accessToken"] == OWNER
            assert (await client.post("/v1/e2e/timing/lookup", headers={**HEADERS, "Authorization": "Bearer " + "z" * 43}, json={"taskId": "task"})).status_code == 404
            assert not app.state.coordinator.jobs
            # Cache survives the HTTP operation without another donor execution.
            assert (await upload(client)).status_code == 200


@pytest.mark.anyio
async def test_contract_C_JOB_1_worker_cannot_complete_another_task_or_model(tmp_path):
    """contract C-JOB-1: a worker cannot complete another task's or model's job."""
    async with environment(tmp_path) as (_, client):
        credentials = await register(client)
        async with pending(upload(client)) as request:
            lease = await next_lease(client, credentials)
            assert (await complete(client, credentials, lease, timing("other-task"))).status_code == 422
            assert (await request).status_code == 503
            assert (await client.post("/v1/e2e/timing/lookup", headers=HEADERS, json={"taskId": "task"})).status_code == 404


@pytest.mark.anyio
async def test_timing_must_be_ctc_timing_not_llm_rows(tmp_path):
    async with environment(tmp_path) as (_, client):
        credentials = await register(client)
        async with pending(upload(client)) as request:
            lease = await next_lease(client, credentials)
            assert (await complete(client, credentials, lease, draft_text())).status_code == 422
            assert (await request).status_code == 503


@pytest.mark.anyio
async def test_healthy_compatible_official_wins_over_idle_donor(tmp_path):
    calls = []
    def official(request):
        calls.append(request.url.path)
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability(drafting=False))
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
            return httpx.Response(200, json=MODEL.capability(drafting=False))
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
async def test_contract_C_BUSY_1_duplicate_upload_outliving_its_wait_answers_503(tmp_path):
    """contract C-BUSY-1: a duplicate upload outliving its wait on the first flight answers 503."""
    started, release = asyncio.Event(), asyncio.Event()
    async def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability(drafting=False))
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
async def test_contract_C_BUSY_1_timing_beyond_cache_capacity_answers_503(tmp_path):
    """contract C-BUSY-1: a timing beyond the cache capacity answers 503."""
    def official(request):
        if request.url.path.endswith("capabilities"):
            return httpx.Response(200, json=MODEL.capability(drafting=False))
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
@pytest.mark.parametrize("invalid", [
    {"privateValidation": True}, {"ready": 1},
    {"neuralCpuFallback": 0}, {"llm": 0}, {"llm": True},
])
async def test_unadmitted_official_reports_never_receive_original_audio(tmp_path, invalid):
    def official(request):
        assert request.url.path.endswith("/capabilities"), "unadmitted host received Original audio"
        return httpx.Response(200, json={**MODEL.capability(drafting=False), **invalid})
    async with environment(tmp_path, official, queue_seconds=1) as (_, client):
        assert (await client.get("/v1/e2e/capabilities")).status_code == 503
        assert (await upload(client)).status_code == 503
