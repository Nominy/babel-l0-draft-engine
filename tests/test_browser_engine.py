from __future__ import annotations

import io
import json
import hashlib
from pathlib import Path
import wave
from types import SimpleNamespace

import pytest

from l0_draft_engine import browser_engine as module
from l0_draft_engine.browser_engine import BrowserDraftEngine
from l0_draft_engine.config import Settings
from l0_draft_engine.engine import DraftInputError, ModelUnavailableError
from l0_draft_engine.enhancement import EnhancementModel, EnhancementPayload, MODEL_ID, SOURCE_GRAPH_SHA256
from l0_draft_engine.inference_release import RELEASE_ID
from l0_draft_engine.schemas import DraftPayload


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


def preflight_rpc(captured, fault=None):
    """Binary protocol fixture for the engine's own two-lane request; it echoes, it does not infer."""
    def rpc(operation, *, on_progress, payload, paths, outputs):
        assert operation == "enhance"
        assert [track["fieldName"] for track in payload["tracks"]] == ["audio:1", "audio:2"]
        captured.extend(Path(value) for value in [*paths.values(), *outputs.values()])
        if fault == "worker":
            raise ModelUnavailableError("Error: No hardware WebGPU adapter")
        tracks = []
        for index, source in enumerate(payload["tracks"]):
            audio = Path(paths[source["fieldName"]]).read_bytes()
            on_progress({"trackId": source["trackId"], "trackIndex": index, "trackCount": 2,
                         "completedChunks": 1, "totalChunks": 1, "phase": "encoding"})
            Path(outputs[source["fieldName"]]).write_bytes(audio[:-2] if fault == "incomplete" else audio)
            tracks.append({**{key: value for key, value in source.items() if key != "fieldName"},
                           "mimeType": "audio/wav", "wavSha256": hashlib.sha256(audio).hexdigest(),
                           "totalBytes": len(audio), "chunkCount": 1})
        if fault == "order":
            tracks.reverse()
        return {"model": MODEL_ID, "modelSha256": "invalid" if fault == "build" else MODEL["sha256"], "tracks": tracks}
    return rpc


@pytest.mark.parametrize("fault", ["worker", "incomplete", "order", "build"])
def test_prepare_does_not_advertise_unproved_enhancement(monkeypatch, fault):
    engine, _, stopped = rpc_engine(monkeypatch, [])
    captured = []
    monkeypatch.setattr(engine, "_call", preflight_rpc(captured, fault))
    with pytest.raises(ModelUnavailableError):
        engine.prepare()
    assert stopped == ([] if fault == "worker" else [True])
    assert not engine.health()["ok"]
    assert "enhancement" not in engine.health()
    assert captured and all(not path.exists() for path in captured)


def test_contract_C_ENHANCE_2_prepare_advertises_the_build_that_enhanced_its_generated_lanes(monkeypatch):
    """contract C-ENHANCE-2: startup proves ZipEnhancer on two generated lanes and advertises that build."""
    engine, _, stopped = rpc_engine(monkeypatch, [])
    captured = []
    monkeypatch.setattr(engine, "_call", preflight_rpc(captured))
    health = engine.prepare()
    assert health["ok"] and health["release"] == RELEASE_ID
    assert health["enhancement"] == {**MODEL, "provider": "webgpu"}
    assert engine._enhancement == EnhancementModel.model_validate(MODEL)
    assert len(captured) == 4 and all(not path.exists() for path in captured)
    assert stopped == []


@pytest.mark.parametrize("manifest", [None, {"id": "local-lfm3-ctc-hint-2026-11-13-r1", "remoteReleaseId": RELEASE_ID}])
def test_contract_C_ENHANCE_2_runtime_of_another_speech_model_refuses_timing_and_drafting_without_reaching_the_worker(
        monkeypatch, tmp_path, manifest):
    """contract C-ENHANCE-2: a runtime of another speech model answers timing/drafting 503, worker untouched."""
    if manifest is not None:
        (tmp_path / "model-release.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("BABEL_INFERENCE_WORKER", str(tmp_path / "worker.mjs"))
    engine, pipe, stopped = rpc_engine(monkeypatch, [])
    engine._prepared = True
    for call in (lambda: engine.transcribe(None, {}), lambda: engine.draft(None)):
        with pytest.raises(ModelUnavailableError, match="enhancement only"):
            call()
    assert pipe.getvalue() == ""
    assert stopped == []


def test_runtime_of_this_release_still_reaches_the_timing_rpc(monkeypatch, tmp_path):
    (tmp_path / "model-release.json").write_text(json.dumps({"id": RELEASE_ID}), encoding="utf-8")
    monkeypatch.setenv("BABEL_INFERENCE_WORKER", str(tmp_path / "worker.mjs"))
    engine, pipe, _ = rpc_engine(monkeypatch, [{"id": IDENTITY, "error": "Error: reached the runtime"}])
    engine._prepared = True
    payload = DraftPayload(taskId="timing", tracks=[
        {"lane": "speaker-1", "fieldName": "audio:1"}, {"lane": "speaker-2", "fieldName": "audio:2"}])
    with pytest.raises(ModelUnavailableError, match="reached the runtime"):
        engine.transcribe(payload, {"speaker-1": tmp_path / "1.wav", "speaker-2": tmp_path / "2.wav"})
    assert json.loads(pipe.getvalue())["operation"] == "transcribe"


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
