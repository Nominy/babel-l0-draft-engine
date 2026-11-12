from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
from types import SimpleNamespace
import wave
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from l0_draft_engine.app import create_app
from l0_draft_engine.config import Settings
from l0_draft_engine.engine import DraftEngine
from l0_draft_engine.schemas import (
    DraftPayload,
    DraftResponse,
    DraftRow,
    TrackSpec,
    TimingSegment,
    TranscriptionResponse,
    TranscriptionToken,
    TranscriptionTrack,
)

@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"

PROXY_HEADERS = {"X-Babel-Local-Engine": "1"}


def wav_bytes(channels: int = 1, frames: int = 1600) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x01\x00" * frames * channels)
    return output.getvalue()


class FakeEngine(DraftEngine):
    def __init__(self, *, hold_first_draft: bool = False) -> None:
        super().__init__(
            Settings(device="cpu", model_idle_seconds=0),
            asr_factory=object,
        )
        self.draft_calls = 0
        self.transcribe_calls = 0
        self.paths: list[Path] = []
        self.active_drafts = 0
        self.max_active_drafts = 0
        self.first_draft_started = threading.Event()
        self.release_first_draft = threading.Event()
        self._draft_state_lock = threading.Lock()
        if not hold_first_draft:
            self.release_first_draft.set()

    def draft(self, timing, options=None) -> DraftResponse:
        with self._draft_state_lock:
            self.draft_calls += 1
            call_number = self.draft_calls
            self.active_drafts += 1
            self.max_active_drafts = max(self.max_active_drafts, self.active_drafts)
        try:
            assert timing.taskId == "task-1"
            assert len(timing.tracks) == 2
            if call_number == 1:
                self.first_draft_started.set()
                if not self.release_first_draft.wait(timeout=5):
                    raise TimeoutError("test did not release the first draft")
            return DraftResponse(
                rows=[
                    DraftRow(
                        id="aab3266d-21b8-5082-814d-b2a5df1e15be",
                        lane="speaker-1",
                        startSeconds=0.0,
                        endSeconds=0.1,
                        text="Мгм.",
                    )
                ],
                summary={"rowCount": 1},
                models={"asr": "mock"},
            )
        finally:
            with self._draft_state_lock:
                self.active_drafts -= 1

    def transcribe(self, payload, paths) -> TranscriptionResponse:
        with self._draft_state_lock:
            self.transcribe_calls += 1
            self.active_drafts += 1
            self.max_active_drafts = max(self.max_active_drafts, self.active_drafts)
        try:
            self.paths = list(paths.values())
            assert set(paths) == {"speaker-1", "speaker-2"}
            assert all(path.is_file() for path in paths.values())
            return TranscriptionResponse(
                taskId=payload.taskId,
                tracks=[
                    TranscriptionTrack(
                        lane="speaker-1",
                        tokens=[
                            TranscriptionToken(
                                id="timing-1",
                                text="Привет",
                                startSeconds=0.01,
                                endSeconds=0.08,
                            )
                        ],
                        segments=[TimingSegment(
                            id="speaker-1-segment", startSeconds=0, endSeconds=0.1,
                            startSample=0, endSample=1600, sampleRate=16_000,
                        )],
                        pcmSha256="a" * 64, sampleRate=16_000,
                    ),
                    TranscriptionTrack(
                        lane="speaker-2", tokens=[], segments=[],
                        pcmSha256="b" * 64, sampleRate=16_000,
                    ),
                ],
                summary={"trackCount": 2, "tokenCount": 1},
                models={"asr": "mock"},
            )
        finally:
            with self._draft_state_lock:
                self.active_drafts -= 1


def payload(tracks: int = 2) -> str:
    values = [{"lane": f"speaker-{index}", "fieldName": f"audio:{index}"} for index in range(1, tracks + 1)]
    return json.dumps({"taskId": "task-1", "tracks": values})


def timing_payload() -> dict[str, object]:
    return {
        "timing": {
            "taskId": "task-1",
            "tracks": [
                {
                    "lane": "speaker-1", "pcmSha256": "a" * 64, "sampleRate": 16_000,
                    "tokens": [{"id": "timing-1", "text": "Привет",
                                "startSeconds": 0.01, "endSeconds": 0.08}],
                    "segments": [{"id": "speaker-1-segment", "startSeconds": 0,
                                  "endSeconds": 0.1, "startSample": 0,
                                  "endSample": 1600, "sampleRate": 16_000}],
                },
                {"lane": "speaker-2", "tokens": [], "segments": [],
                 "pcmSha256": "b" * 64, "sampleRate": 16_000},
            ],
            "summary": {"tokenCount": 1}, "models": {"asr": "mock"},
        }
    }


def test_track_lanes_accept_human_and_cyrillic_labels() -> None:
    draft_payload = DraftPayload.model_validate(
        {
            "taskId": "task-1",
            "tracks": [
                {"lane": "Speaker 1", "fieldName": "audio:1"},
                {"lane": "Говорящий 2", "fieldName": "audio:2"},
            ],
        }
    )

    assert [track.lane for track in draft_payload.tracks] == [
        "Speaker 1",
        "Говорящий 2",
    ]


def test_track_field_name_remains_a_safe_multipart_identifier() -> None:
    with pytest.raises(ValidationError, match="must contain only letters"):
        TrackSpec.model_validate({"lane": "Speaker 1", "fieldName": "audio field"})


@pytest.mark.parametrize("lane", ["Speaker\n1", "Говорящий\u007f2"])
def test_track_lane_rejects_control_characters(lane: str) -> None:
    with pytest.raises(ValidationError, match="must not contain control characters"):
        TrackSpec.model_validate({"lane": lane, "fieldName": "audio:1"})


def test_track_lane_preserves_length_limit() -> None:
    with pytest.raises(ValidationError):
        TrackSpec.model_validate({"lane": "С" * 129, "fieldName": "audio:1"})


@pytest.mark.anyio
async def test_health_does_not_load_models(tmp_path: Path, monkeypatch) -> None:
    # This tests model residency, independently of optional legacy runtimes.
    monkeypatch.setattr("l0_draft_engine.engine.find_spec", lambda _name: object())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    called = False

    def forbidden_factory():
        nonlocal called
        called = True
        raise AssertionError("health loaded a model")

    gigaam_path = tmp_path / "gigaam.ckpt"
    punctuation_path = tmp_path / "punctuation"
    gigaam_path.touch()
    punctuation_path.mkdir()
    for name in ("model.safetensors", "config.json", "tokenizer.json"):
        (punctuation_path / name).touch()
    settings = Settings(
        device="cpu",
        gigaam_model_path=gigaam_path,
        punctuation_model_path=punctuation_path,
    )
    engine = DraftEngine(
        settings,
        asr_factory=forbidden_factory,
        formatter_factory=forbidden_factory,
    )
    app = create_app(settings, engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["device"] == "cpu"
    assert response.json()["models"]["asr"]["loaded"] is False
    assert response.json()["models"]["asr"]["cached"] is True
    assert called is False


@pytest.mark.anyio
async def test_transcribe_uses_multipart_contract_and_cleans_temp_files() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/v1/transcribe",
            data={"payload": payload()},
            files={
                "audio:1": ("first.wav", wav_bytes(), "audio/wav"),
                "audio:2": ("second.wav", wav_bytes(), "audio/wav"),
            },
            headers=PROXY_HEADERS,
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"taskId", "accessToken", "tracks", "summary", "models"}
    assert body["taskId"] == "task-1"
    assert [track["lane"] for track in body["tracks"]] == [
        "speaker-1",
        "speaker-2",
    ]
    assert body["tracks"][0]["tokens"] == [
        {
            "id": "timing-1",
            "text": "Привет",
            "startSeconds": 0.01,
            "endSeconds": 0.08,
        }
    ]
    assert body["tracks"][1]["tokens"] == []
    assert engine.transcribe_calls == 1
    assert engine.paths and all(not path.exists() for path in engine.paths)


@pytest.mark.anyio
async def test_transcribe_rejects_more_than_eight_lanes_or_undeclared_audio() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        nine = await client.post(
            "/v1/transcribe",
            data={"payload": payload(9)},
            files={f"audio:{index}": (f"{index}.wav", wav_bytes(), "audio/wav") for index in range(1, 10)},
            headers=PROXY_HEADERS,
        )
        missing = await client.post(
            "/v1/transcribe",
            data={"payload": payload(3)},
            files={f"audio:{index}": (f"{index}.wav", wav_bytes(), "audio/wav") for index in range(1, 3)},
            headers=PROXY_HEADERS,
        )
    assert nine.status_code == 422
    assert missing.status_code == 422
    assert engine.transcribe_calls == 0


@pytest.mark.anyio
async def test_invalid_payload_returns_a_json_serializable_422() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    invalid_payload = json.dumps(
        {
            "taskId": "task-1",
            "tracks": [
                {"lane": "Speaker\n1", "fieldName": "audio:1"},
                {"lane": "Говорящий 2", "fieldName": "audio:2"},
            ],
        }
    )
    files = {
        "audio:1": ("first.wav", wav_bytes(), "audio/wav"),
        "audio:2": ("second.wav", wav_bytes(), "audio/wav"),
    }

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/v1/transcribe",
            data={"payload": invalid_payload},
            files=files,
            headers=PROXY_HEADERS,
        )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["loc"] == ["tracks", 0, "lane"]
    assert "ctx" not in detail[0]
    json.dumps(detail)
    assert engine.transcribe_calls == 0


@pytest.mark.anyio
async def test_transcribe_rejects_stereo_track_before_inference() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    files = {
        "audio:1": ("first.wav", wav_bytes(channels=2), "audio/wav"),
        "audio:2": ("second.wav", wav_bytes(), "audio/wav"),
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/v1/transcribe",
            data={"payload": payload()},
            files=files,
            headers=PROXY_HEADERS,
        )
    assert response.status_code == 422
    assert "mono" in response.json()["detail"]
    assert engine.transcribe_calls == 0


@pytest.mark.anyio
async def test_request_content_length_limit_is_enforced_before_form_parsing() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/v1/transcribe",
            content=b"ignored",
            headers={
                **PROXY_HEADERS,
                "Content-Length": str(settings.max_request_bytes + 1),
            },
        )
    assert response.status_code == 413
    assert engine.transcribe_calls == 0

@pytest.mark.anyio
async def test_chunked_request_body_limit_cannot_be_bypassed() -> None:
    settings = Settings(max_track_bytes=1024, max_request_bytes=4096)
    engine = FakeEngine()
    app = create_app(settings, engine)

    async def oversized_body():
        yield b"--boundary\r\nContent-Disposition: form-data; name=\"payload\"\r\n\r\n"
        yield b"x" * settings.max_request_bytes
        yield b"\r\n--boundary--\r\n"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/v1/transcribe",
            content=oversized_body(),
            headers={
                **PROXY_HEADERS,
                "Content-Type": "multipart/form-data; boundary=boundary",
            },
        )
    assert response.status_code == 413
    assert engine.transcribe_calls == 0


@pytest.mark.anyio
async def test_draft_requires_proxy_header() -> None:
    settings = Settings()
    engine = FakeEngine()
    app = create_app(settings, engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        forbidden = await client.post("/v1/draft", json=timing_payload())
    assert forbidden.status_code == 403
    assert engine.draft_calls == 0


@pytest.mark.anyio
@pytest.mark.parametrize("mutate", ["unknown-preserved-lane", "duplicate-timing-lane"])
async def test_contract_C_HTTP_2_draft_rejects_options_that_do_not_match_the_timing(mutate: str) -> None:
    """contract C-HTTP-2: /v1/draft options that do not match the timing answer 422, not 500."""
    class Formatter:
        def format_rows(self, rows):
            return [" ".join(row) for row in rows]

    engine = DraftEngine(Settings(device="cpu", model_idle_seconds=0), formatter_factory=Formatter)
    body = timing_payload()
    if mutate == "unknown-preserved-lane":
        body["options"] = {"preserveRows": [{
            "rowId": "row-1", "speakerKey": "speaker-3", "startSeconds": 0.0,
            "endSeconds": 0.1, "text": "старое", "index": 0,
        }]}
    else:
        body["timing"]["tracks"][1]["lane"] = "speaker-1"
    app = create_app(Settings(), engine)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.post("/v1/draft", json=body, headers=PROXY_HEADERS)
    assert response.status_code == 422, response.text


@pytest.mark.anyio
async def test_concurrent_draft_requests_wait_and_execute_one_at_a_time() -> None:
    settings = Settings()
    engine = FakeEngine(hold_first_draft=True)
    app = create_app(settings, engine)

    async def post_draft(client: httpx.AsyncClient) -> httpx.Response:
        return await client.post(
            "/v1/draft", json=timing_payload(), headers=PROXY_HEADERS,
        )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        first_request = asyncio.create_task(post_draft(client))
        assert await asyncio.to_thread(engine.first_draft_started.wait, 2)
        second_request = asyncio.create_task(post_draft(client))
        await asyncio.sleep(0)
        try:
            assert not second_request.done()
            assert engine.draft_calls == 1
            assert engine.max_active_drafts == 1
        finally:
            engine.release_first_draft.set()
        first, second = await asyncio.gather(first_request, second_request)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert engine.draft_calls == 2
    assert engine.max_active_drafts == 1


@pytest.mark.anyio
async def test_draft_admission_rejects_a_fourth_concurrent_request() -> None:
    settings = Settings(max_inflight_requests=3)
    engine = FakeEngine(hold_first_draft=True)
    app = create_app(settings, engine)

    async def post_draft(
        client: httpx.AsyncClient, request_id: str
    ) -> httpx.Response:
        return await client.post(
            "/v1/draft",
            json=timing_payload(),
            headers={**PROXY_HEADERS, "X-Babel-Request-Id": request_id},
        )

    async def wait_until_registered(
        client: httpx.AsyncClient, request_id: str
    ) -> None:
        for _ in range(100):
            if (await client.get(f"/v1/queue/{request_id}")).status_code == 200:
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"queue status never appeared for {request_id}")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        first_task = asyncio.create_task(post_draft(client, "admitted-first"))
        assert await asyncio.to_thread(engine.first_draft_started.wait, 2)
        second_task = asyncio.create_task(post_draft(client, "admitted-second"))
        await wait_until_registered(client, "admitted-second")
        third_task = asyncio.create_task(post_draft(client, "admitted-third"))
        await wait_until_registered(client, "admitted-third")
        try:
            rejected = await client.post(
                "/v1/draft",
                json=timing_payload(),
                headers={
                    **PROXY_HEADERS,
                    "X-Babel-Request-Id": "rejected-fourth",
                    "Origin": "https://dashboard.babel.audio",
                },
            )
            assert rejected.status_code == 429
            assert rejected.headers["retry-after"] == "5"
            assert rejected.headers["access-control-expose-headers"] == "Retry-After"
            assert rejected.json()["detail"] == "too many in-flight requests"
            assert engine.draft_calls == 1
            assert (
                await client.get("/v1/queue/rejected-fourth")
            ).status_code == 404
        finally:
            engine.release_first_draft.set()
            admitted_responses = await asyncio.gather(
                first_task, second_task, third_task
            )

    assert all(response.status_code == 200 for response in admitted_responses)
    assert engine.draft_calls == 3
    assert engine.max_active_drafts == 1


@pytest.mark.anyio
async def test_admission_slot_recovers_after_invalid_and_completed_requests() -> None:
    settings = Settings(max_inflight_requests=1)
    engine = FakeEngine()
    app = create_app(settings, engine)

    async def post_draft(
        client: httpx.AsyncClient, request_payload: dict[str, object]
    ) -> httpx.Response:
        return await client.post(
            "/v1/draft", json=request_payload, headers=PROXY_HEADERS,
        )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        invalid = await post_draft(client, {"timing": {"taskId": "task-1"}})
        after_invalid = await post_draft(client, timing_payload())
        after_completion = await post_draft(client, timing_payload())

    assert invalid.status_code == 422
    assert after_invalid.status_code == 200, after_invalid.text
    assert after_completion.status_code == 200, after_completion.text
    assert engine.draft_calls == 2


@pytest.mark.anyio
async def test_queue_status_reports_running_position_and_completion() -> None:
    settings = Settings()
    engine = FakeEngine(hold_first_draft=True)
    app = create_app(settings, engine)

    async def post_draft(client: httpx.AsyncClient, request_id: str) -> httpx.Response:
        return await client.post(
            "/v1/draft",
            json=timing_payload(),
            headers={**PROXY_HEADERS, "X-Babel-Request-Id": request_id},
        )

    async def wait_for_status(
        client: httpx.AsyncClient, request_id: str
    ) -> httpx.Response:
        for _ in range(100):
            response = await client.get(f"/v1/queue/{request_id}")
            if response.status_code == 200:
                return response
            await asyncio.sleep(0.01)
        raise AssertionError(f"queue status never appeared for {request_id}")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        first_task = asyncio.create_task(post_draft(client, "first-request"))
        assert await asyncio.to_thread(engine.first_draft_started.wait, 2)
        second_task = asyncio.create_task(post_draft(client, "second-request"))
        second_status = await wait_for_status(client, "second-request")
        first_status = await wait_for_status(client, "first-request")

        assert first_status.json() == {
            "requestId": "first-request",
            "status": "running",
            "position": 0,
            "queuedCount": 1,
        }
        assert second_status.json() == {
            "requestId": "second-request",
            "status": "queued",
            "position": 1,
            "queuedCount": 1,
        }
        assert (await client.get("/v1/queue/unknown")).status_code == 404

        engine.release_first_draft.set()
        first_response, second_response = await asyncio.gather(
            first_task, second_task
        )
        assert first_response.status_code == 200
        assert second_response.status_code == 200
        assert (await client.get("/v1/queue/first-request")).json()["status"] == "completed"
        assert (await client.get("/v1/queue/second-request")).json()["status"] == "completed"


@pytest.mark.anyio
async def test_draft_and_transcribe_share_one_inference_queue() -> None:
    settings = Settings()
    engine = FakeEngine(hold_first_draft=True)
    app = create_app(settings, engine)

    async def post(client: httpx.AsyncClient, endpoint: str) -> httpx.Response:
        if endpoint == "/v1/draft":
            return await client.post(endpoint, json=timing_payload(), headers=PROXY_HEADERS)
        return await client.post(
            endpoint,
            data={"payload": payload()},
            files={
                "audio:1": ("first.wav", wav_bytes(), "audio/wav"),
                "audio:2": ("second.wav", wav_bytes(), "audio/wav"),
            },
            headers=PROXY_HEADERS,
        )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        draft_request = asyncio.create_task(post(client, "/v1/draft"))
        assert await asyncio.to_thread(engine.first_draft_started.wait, 2)
        transcription_request = asyncio.create_task(
            post(client, "/v1/transcribe")
        )
        await asyncio.sleep(0)
        try:
            assert not transcription_request.done()
            assert engine.draft_calls == 1
            assert engine.transcribe_calls == 0
            assert engine.max_active_drafts == 1
        finally:
            engine.release_first_draft.set()
        draft_response, transcription_response = await asyncio.gather(
            draft_request, transcription_request
        )

    assert draft_response.status_code == 200, draft_response.text
    assert transcription_response.status_code == 200, transcription_response.text
    assert engine.draft_calls == 1
    assert engine.transcribe_calls == 1
    assert engine.max_active_drafts == 1


@pytest.mark.anyio
async def test_cors_allows_dashboard_and_loopback_origins_only() -> None:
    settings = Settings()
    app = create_app(settings, FakeEngine())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        dashboard = await client.get(
            "/health", headers={"Origin": "https://dashboard.babel.audio"}
        )
        local = await client.get("/health", headers={"Origin": "http://localhost:3000"})
        remote = await client.get("/health", headers={"Origin": "https://example.com"})
    assert dashboard.headers["access-control-allow-origin"] == "https://dashboard.babel.audio"
    assert local.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in remote.headers


@pytest.mark.anyio
async def test_cors_preflight_allows_engine_request_headers() -> None:
    app = create_app(Settings(), FakeEngine())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        response = await client.options(
            "/v1/draft",
            headers={
                "Origin": "https://dashboard.babel.audio",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": (
                    "content-type, x-babel-local-engine, x-babel-request-id"
                ),
            },
        )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "https://dashboard.babel.audio"
    )
    assert "POST" in response.headers["access-control-allow-methods"].split(", ")
    allowed_headers = {
        header.strip().lower()
        for header in response.headers["access-control-allow-headers"].split(",")
    }
    assert {
        "content-type",
        "x-babel-local-engine",
        "x-babel-request-id",
    } <= allowed_headers


@pytest.mark.anyio
async def test_accepted_upload_keeps_models_resident_until_request_finishes() -> None:
    engine = FakeEngine()
    with engine.model_session():
        engine._get_asr()
    app = create_app(Settings(), engine)
    upload_started = asyncio.Event()
    release_upload = asyncio.Event()

    async def uploading_body():
        upload_started.set()
        await release_upload.wait()
        yield b'--upload-end\r\nContent-Disposition: form-data; name="payload"\r\n\r\n{}\r\n--upload-end--\r\n'

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        request = asyncio.create_task(
            client.post(
                "/v1/transcribe",
                content=uploading_body(),
                headers={
                    **PROXY_HEADERS,
                    "Content-Type": "multipart/form-data; boundary=upload-end",
                },
            )
        )
        try:
            await asyncio.wait_for(upload_started.wait(), timeout=2)
            engine.close()
            health = (await client.get("/health")).json()
            assert health["models"]["asr"]["loaded"] is True
        finally:
            release_upload.set()
            response = await request
        assert response.status_code == 422
        health = (await client.get("/health")).json()
        assert health["models"]["asr"]["loaded"] is False


@pytest.mark.parametrize("queue_second", [False, True])
@pytest.mark.anyio
async def test_cancellation_holds_models_until_last_worker_finishes(
    queue_second: bool,
) -> None:
    second_started = threading.Event()
    release_second = threading.Event()

    class QueuedEngine(FakeEngine):
        def draft(self, timing, options=None):
            if self.draft_calls == 1:
                second_started.set()
                if not release_second.wait(timeout=5):
                    raise TimeoutError("test did not release the second draft")
            assert self.model_summary()["asr"]["loaded"] is True
            return super().draft(timing, options)

    engine = QueuedEngine(hold_first_draft=True)
    with engine.model_session():
        engine._get_asr()
    app = create_app(Settings(), engine)
    registered = asyncio.Event()
    original_register = app.state.inference_queue.register

    def register(request_id):
        ticket = original_register(request_id)
        if request_id == "waiting":
            registered.set()
        return ticket

    app.state.inference_queue.register = register

    async def post_draft(client, request_id):
        return await client.post(
            "/v1/draft",
            json=timing_payload(),
            headers={**PROXY_HEADERS, "X-Babel-Request-Id": request_id},
        )

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        first = asyncio.create_task(post_draft(client, "running"))
        second = None
        try:
            assert await asyncio.to_thread(engine.first_draft_started.wait, 2)
            if queue_second:
                second = asyncio.create_task(post_draft(client, "waiting"))
                await asyncio.wait_for(registered.wait(), timeout=2)
                status = (await client.get("/v1/queue/waiting")).json()
                assert status["status"] == "queued"
            first.cancel()
            await asyncio.sleep(0)
            engine.close()
            assert engine.model_summary()["asr"]["loaded"] is True
            assert not first.done()

            engine.release_first_draft.set()
            if queue_second:
                assert await asyncio.to_thread(second_started.wait, 2)
            with pytest.raises(asyncio.CancelledError):
                await first
            assert engine.model_summary()["asr"]["loaded"] is queue_second
        finally:
            engine.release_first_draft.set()
            release_second.set()
            results = await asyncio.gather(
                *([first, second] if second is not None else [first]),
                return_exceptions=True,
            )
        if queue_second:
            assert results[1].status_code == 200
        assert engine.model_summary()["asr"]["loaded"] is False


@pytest.mark.anyio
async def test_application_shutdown_releases_loaded_models() -> None:
    engine = FakeEngine()
    with engine.model_session():
        engine._get_asr()
    app = create_app(Settings(), engine)

    async with app.router.lifespan_context(app):
        assert engine.model_summary()["asr"]["loaded"] is True

    assert engine.model_summary()["asr"]["loaded"] is False
    with pytest.raises(RuntimeError):
        with engine.model_session():
            pytest.fail("shutdown engine accepted new work")
