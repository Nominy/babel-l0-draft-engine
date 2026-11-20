from __future__ import annotations

import io
import json
import hashlib
import wave
from types import SimpleNamespace

import pytest

from l0_draft_engine import browser_engine as module
from l0_draft_engine.browser_engine import BrowserDraftEngine
from l0_draft_engine.config import Settings
from l0_draft_engine.engine import DraftInputError, ModelUnavailableError
from l0_draft_engine.enhancement import EnhancementModel, EnhancementPayload, MODEL_ID, SOURCE_GRAPH_SHA256
from l0_draft_engine.inference_release import RELEASE_ID


IDENTITY = "1" * 32
MODEL = {"id": MODEL_ID, "sha256": "2" * 64, "sourceGraphSha256": SOURCE_GRAPH_SHA256}


def rpc_engine(monkeypatch, messages):
    engine = BrowserDraftEngine(Settings())
    pipe = io.StringIO()
    engine._process = SimpleNamespace(stdin=pipe, poll=lambda: None)
    monkeypatch.setattr(engine, "_start", lambda: None)
    stopped = []
    monkeypatch.setattr(engine, "_stop", lambda: stopped.append(True))
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex=IDENTITY))
    for message in messages:
        engine._responses.put(message)
    return engine, pipe, stopped


def test_rpc_consumes_owned_progress_before_owned_final(monkeypatch):
    events = [{"completedChunks": 0}, {"completedChunks": 1}]
    engine, pipe, stopped = rpc_engine(monkeypatch, [
        *({"id": IDENTITY, "progress": event} for event in events),
        {"id": IDENTITY, "result": {"tracks": ["left", "right"]}},
    ])
    received = []
    assert engine._call("enhance", on_progress=received.append) == {"tracks": ["left", "right"]}
    assert received == events
    assert json.loads(pipe.getvalue())["id"] == IDENTITY
    assert not stopped


@pytest.mark.parametrize("message", [
    {"id": "2" * 32, "progress": {}},
    {"id": "2" * 32, "result": {}},
    {"id": IDENTITY, "progress": {}, "result": {}},
    {"id": IDENTITY},
    [],
    None,
])
def test_rpc_rejects_unowned_or_ambiguous_messages(monkeypatch, message):
    engine, _, stopped = rpc_engine(monkeypatch, [message])
    received = []
    with pytest.raises(ModelUnavailableError):
        engine._call("enhance", on_progress=received.append)
    assert received == []
    assert stopped == [True]


def test_rpc_rejects_progress_for_nonprogress_operation(monkeypatch):
    engine, _, stopped = rpc_engine(monkeypatch, [{"id": IDENTITY, "progress": {}}])
    with pytest.raises(ModelUnavailableError):
        engine._call("draft")
    assert stopped == [True]


def test_rpc_progress_does_not_renew_absolute_deadline(monkeypatch):
    engine, _, stopped = rpc_engine(monkeypatch, [])
    monkeypatch.setenv("BABEL_INFERENCE_RPC_SECONDS", "10")
    clock = iter([100.0, 101.0, 109.0, 111.0])
    monkeypatch.setattr(module.time, "monotonic", lambda: next(clock))
    timeouts = []

    def receive(*, timeout):
        timeouts.append(timeout)
        return {"id": IDENTITY, "progress": {"completedChunks": len(timeouts)}}

    engine._responses = SimpleNamespace(get=receive)
    with pytest.raises(ModelUnavailableError, match="timed out"):
        engine._call("enhance", on_progress=lambda _: None)
    assert timeouts == [9.0, 1.0]
    assert stopped == [True]


@pytest.mark.parametrize("value", ["nan", "inf", "1e300", "0", "-5", "eight"])
def test_contract_C_RPC_1_rpc_rejects_unusable_timeout_before_sending(monkeypatch, value):
    """contract C-RPC-1: unusable BABEL_INFERENCE_RPC_SECONDS is rejected before anything is sent."""
    # nan blocked forever in Queue.get, inf/huge raised OverflowError after the request was
    # written (its late reply then desynchronized the next call), 0/negative killed the backend.
    engine, pipe, stopped = rpc_engine(monkeypatch, [])
    monkeypatch.setenv("BABEL_INFERENCE_RPC_SECONDS", value)

    def receive(*, timeout):
        raise AssertionError(f"waited with timeout {timeout!r}")

    engine._responses = SimpleNamespace(get=receive)
    with pytest.raises(ModelUnavailableError, match="BABEL_INFERENCE_RPC_SECONDS"):
        engine._call("draft")
    assert pipe.getvalue() == ""
    assert not stopped


def test_rpc_invalid_progress_stops_before_final(monkeypatch):
    engine, _, stopped = rpc_engine(monkeypatch, [
        {"id": IDENTITY, "progress": {}}, {"id": IDENTITY, "result": {}},
    ])

    def reject(_):
        raise ValueError("wrong track")

    with pytest.raises(ModelUnavailableError):
        engine._call("enhance", on_progress=reject)
    assert stopped == [True]
    assert engine._responses.qsize() == 1


@pytest.mark.parametrize("capability", [None, {**MODEL, "provider": "cpu"},
                                          {**MODEL, "provider": "webgpu", "sha256": "invalid"}])
def test_prepare_does_not_advertise_unproved_enhancement(monkeypatch, capability):
    engine, _, stopped = rpc_engine(monkeypatch, [{"id": IDENTITY, "result": {
        "ok": True, "release": RELEASE_ID, "provider": "webgpu", "enhancement": capability,
    }}])
    with pytest.raises(ModelUnavailableError):
        engine.prepare()
    assert stopped == [True]
    assert not engine.health()["ok"]
    assert "enhancement" not in engine.health()


def test_prepare_advertises_exact_preflight_capability(monkeypatch):
    engine, _, _ = rpc_engine(monkeypatch, [{"id": IDENTITY, "result": {
        "ok": True, "release": RELEASE_ID, "provider": "webgpu", "enhancement": {**MODEL, "provider": "webgpu"},
    }}])
    health = engine.prepare()
    assert health["ok"]
    assert health["enhancement"] == {**MODEL, "provider": "webgpu"}
    assert engine._enhancement == EnhancementModel.model_validate(MODEL)


def prepared_enhancement_case(monkeypatch, tmp_path, result_sha=MODEL["sha256"]):
    engine, _, stopped = rpc_engine(monkeypatch, [])
    engine._prepared = True
    engine._enhancement = EnhancementModel.model_validate(MODEL)
    paths, tracks, results = {}, [], []
    for index in (1, 2):
        filename = tmp_path / f"lane-{index}.wav"
        with wave.open(str(filename), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b"\x01\x00" * 8)
        digest = hashlib.sha256(filename.read_bytes()).hexdigest()
        identity = dict(trackId=f"lane-{index}", speakerKey=str(index), trackLabel=f"Speaker {index}",
                        sourceSha256=digest, sampleRate=16000, frameCount=8)
        field = f"audio:{index}"
        paths[field] = filename
        tracks.append({**identity, "fieldName": field})
        results.append({**identity, "mimeType": "audio/wav", "wavSha256": digest,
                        "totalBytes": filename.stat().st_size, "chunkCount": 1})
    payload = EnhancementPayload.model_validate({
        "taskId": "compatible-client", "model": {**MODEL, "sha256": "3" * 64}, "tracks": tracks,
    })
    calls = []

    def inference(operation, **values):
        calls.append(operation)
        return {"model": MODEL_ID, "modelSha256": result_sha, "tracks": results}

    monkeypatch.setattr(engine, "_call", inference)
    return engine, payload, paths, calls, stopped


def test_contract_C_ENHANCE_1_client_build_fingerprint_does_not_reject_the_same_model(monkeypatch, tmp_path):
    """contract C-ENHANCE-1: compatible client builds use the backend's prepared implementation."""
    engine, payload, paths, calls, stopped = prepared_enhancement_case(monkeypatch, tmp_path)
    result = engine.enhance(payload, paths, paths, lambda _: None)
    assert result.modelSha256 == MODEL["sha256"]
    assert payload.model.sha256 == "3" * 64
    assert result.modelSha256 != payload.model.sha256
    assert [track.trackId for track in result.tracks] == ["lane-1", "lane-2"]
    assert calls == ["enhance"]
    assert stopped == []


def test_contract_C_ENHANCE_1_wrong_backend_result_build_is_still_rejected(monkeypatch, tmp_path):
    """contract C-ENHANCE-1: client build tolerance never accepts an unprepared worker result."""
    engine, payload, paths, _, stopped = prepared_enhancement_case(monkeypatch, tmp_path, "4" * 64)
    with pytest.raises(ModelUnavailableError, match="result validation failed"):
        engine.enhance(payload, paths, paths, lambda _: None)
    assert stopped == [True]


def test_contract_C_ENHANCE_1_changed_source_graph_is_rejected_before_inference(monkeypatch, tmp_path):
    """contract C-ENHANCE-1: only the same model graph may cross client-build boundaries."""
    engine, payload, paths, calls, stopped = prepared_enhancement_case(monkeypatch, tmp_path)
    payload.model = payload.model.model_copy(update={"sourceGraphSha256": "4" * 64})
    with pytest.raises(DraftInputError, match="does not match the prepared backend"):
        engine.enhance(payload, paths, paths, lambda _: None)
    assert calls == []
    assert stopped == []
