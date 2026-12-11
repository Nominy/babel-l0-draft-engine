from __future__ import annotations

import json
import os
from pathlib import Path
import time

import httpx
import pytest

from l0_draft_engine import coordinator as coordinator_module
from l0_draft_engine.coordinator import CoordinatorSettings, TimingCache, create_app
from l0_draft_engine.e2e_swarm import E2EModel
from l0_draft_engine.schemas import TranscriptionResponse
from l0_draft_engine.inference_release import RELEASE_ID


TOKEN = "a" * 43
OTHER_TOKEN = "b" * 43


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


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


def settings(tmp_path: Path) -> CoordinatorSettings:
    model = E2EModel(protocol="babel-e2e-swarm-model-v2", release="replacement-test", llm=None,
                     **{key: "1" * 64 for key in ("checkpointSha256", "graphSha256", "sidecarSha256",
                                                   "frontendSha256", "segmentationSha256")})
    return CoordinatorSettings(max_track_bytes=4096, max_request_bytes=12_000, cache_dir=tmp_path, e2e_model=model)


def cache(directory: Path, max_bytes: int = 4 * 1024**3) -> TimingCache:
    return TimingCache(directory, max_bytes, response_model=TranscriptionResponse)


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/v1/e2e/draft", "/v1/e2e/timing/lookup"])
async def test_contract_C_HTTP_1_public_task_json_bodies_use_the_json_limit_not_the_upload_limit(
        monkeypatch, tmp_path: Path, path: str) -> None:
    """contract C-HTTP-1: public /v1/e2e/draft and /v1/e2e/timing/lookup JSON bodies are bounded by the JSON limit."""
    monkeypatch.setattr(coordinator_module, "WORKER_BODY_BYTES", 64)
    app = create_app(settings(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        response = await client.post(path, json={"taskId": "t" * 100},
                                     headers={"Authorization": f"Bearer {TOKEN}", "X-Babel-E2E-Release": "replacement-test"})
        assert response.status_code == 413


@pytest.mark.anyio
async def test_contract_C_HTTP_1_oversized_worker_json_answers_413_not_a_parse_error(monkeypatch, tmp_path: Path) -> None:
    """contract C-HTTP-1: an oversized JSON body answers 413, not a 400 parse error."""
    monkeypatch.setattr(coordinator_module, "WORKER_BODY_BYTES", 64)
    app = create_app(settings(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://coordinator") as client:
        response = await client.post("/v1/workers/lease", json={"workerId": "w" * 100, "token": "t"})
        assert response.status_code == 413
        assert response.json() == {"detail": "request exceeds size limit"}


def test_timing_cache_rotates_under_byte_limit_and_keeps_private_records(tmp_path: Path) -> None:
    timing = cache(tmp_path / "timing")
    first = TranscriptionResponse.model_validate({**timing_result("first/path"), "accessToken": TOKEN})
    second = TranscriptionResponse.model_validate(timing_result("second/path"))
    digest = "1" * 64
    timing.put(first, TOKEN, digest)
    assert timing.get(first.taskId, OTHER_TOKEN) is None
    assert timing.get(first.taskId, TOKEN, "2" * 64) is None
    first_path = next(timing.directory.glob("*.json"))
    record = first_path.read_text(encoding="utf-8")
    assert f'"{TOKEN}"' not in record
    assert "accessToken" not in json.loads(record)["timing"]
    first_size = first_path.stat().st_size
    timing.max_bytes = first_size + first_size // 2
    timing.put(second, TOKEN, digest)
    assert timing.get(first.taskId, TOKEN) is None
    assert timing.get(second.taskId, TOKEN, digest) is not None
    assert cache(tmp_path / "timing", timing.max_bytes).get(second.taskId, TOKEN) is not None


def test_timing_cache_eviction_keeps_the_record_just_written(tmp_path: Path) -> None:
    timing = cache(tmp_path / "timing")
    first = TranscriptionResponse.model_validate(timing_result("first/path"))
    second = TranscriptionResponse.model_validate(timing_result("second/path"))
    digest = "1" * 64
    timing.put(first, TOKEN, digest)
    first_path = next(timing.directory.glob("*.json"))
    # Coarse timestamps or a clock step can give an older record an equal or later mtime.
    later = time.time_ns() + 3600 * 10**9
    os.utime(first_path, ns=(later, later))
    timing.max_bytes = first_path.stat().st_size * 3 // 2
    timing.put(second, TOKEN, digest)
    assert timing.get(second.taskId, TOKEN, digest) is not None
    assert timing.get(first.taskId, TOKEN) is None


def test_timing_cache_removes_interrupted_temporary_writes(tmp_path: Path) -> None:
    directory = tmp_path / "timing"
    directory.mkdir()
    # A write interrupted before os.replace leaves an uncounted .timing-* file forever.
    leftover = directory / ".timing-interrupted"
    leftover.write_bytes(b"{" * 4096)
    cache(directory)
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
