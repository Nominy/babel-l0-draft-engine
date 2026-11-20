"""Trusted backend using the exact released client runtime over a private pipe."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue, Empty
import random
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from .engine import DraftInputError, ModelUnavailableError
from .inference_release import RELEASE_ID, validate_punctuated_timing
from .schemas import DraftPayload, TranscriptionResponse, DraftResponse, DraftOptions
from .enhancement import (
    COPY_BYTES, MODEL_ID, SOURCE_GRAPH_SHA256, EnhancementModel, EnhancementPayload, EnhancementProgress,
    EnhancementResult, _validate_wav,
)


def _preflight_wav(seed: int) -> bytes:
    """One second of seeded 16 kHz noise as a canonical mono PCM16 WAV."""
    pcm = random.Random(seed).randbytes(32000)
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm)


def _runtime_release() -> str | None:
    """The speech-model release of the packaged runtime; Gold's build puts model-release.json beside the worker."""
    try:
        manifest = Path(os.environ.get("BABEL_INFERENCE_WORKER", "")).with_name("model-release.json")
        return json.loads(manifest.read_text(encoding="utf-8"))["id"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _rpc_seconds() -> float:
    raw = os.environ.get("BABEL_INFERENCE_RPC_SECONDS", "840")
    try:
        seconds = float(raw)
    except ValueError:
        seconds = math.nan
    # Queue.get hangs on nan and overflows past TIMEOUT_MAX; reject before sending a request.
    if not 0 < seconds <= threading.TIMEOUT_MAX:
        raise ModelUnavailableError("BABEL_INFERENCE_RPC_SECONDS must be a positive finite number of seconds")
    return seconds


class BrowserDraftEngine:
    def __init__(self, settings):
        self.settings = settings
        self._process = None
        self._responses = Queue()
        self._lock = threading.RLock()
        self._prepared = False
        self._enhancement = None
        self._closed = False

    @contextmanager
    def model_session(self):
        if self._closed:
            raise ModelUnavailableError("The browser backend is closed")
        yield

    def _start(self):
        if self._closed:
            raise ModelUnavailableError("The browser backend is closed")
        if self._process is not None and self._process.poll() is None:
            return
        worker = Path(os.environ.get("BABEL_INFERENCE_WORKER", ""))
        if not worker.is_file() or not os.environ.get("BABEL_INFERENCE_PROFILE"):
            raise ModelUnavailableError("Configure BABEL_INFERENCE_WORKER and a dedicated BABEL_INFERENCE_PROFILE")
        self._responses = Queue()
        self._prepared = False
        self._process = subprocess.Popen(
            [os.environ.get("BABEL_INFERENCE_NODE", "node"), str(worker.resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
            text=True, encoding="utf-8", bufsize=1,
        )
        responses, process = self._responses, self._process
        def read_responses():
            try:
                for line in process.stdout:
                    try:
                        responses.put(json.loads(line))
                    except ValueError:
                        responses.put({"error": "Backend emitted invalid RPC data"})
            finally:
                responses.put(None)
        threading.Thread(target=read_responses, daemon=True).start()

    def _call(self, operation, *, on_progress=None, **values):
        with self._lock:
            seconds = _rpc_seconds()
            self._start()
            identity = uuid.uuid4().hex
            deadline = time.monotonic() + seconds
            try:
                self._process.stdin.write(json.dumps({"id": identity, "operation": operation, **values}) + "\n")
                self._process.stdin.flush()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise Empty
                    result = self._responses.get(timeout=remaining)
                    if not isinstance(result, dict) or result.get("id") != identity:
                        raise ValueError("Backend RPC lost its request ownership")
                    if "progress" in result:
                        if set(result) != {"id", "progress"} or on_progress is None:
                            raise ValueError("Unexpected backend RPC progress")
                        on_progress(result["progress"])
                        continue
                    if set(result) == {"id", "error"} and isinstance(result["error"], str):
                        raise ModelUnavailableError(result["error"])
                    if set(result) != {"id", "result"} or not isinstance(result["result"], dict):
                        raise ValueError("Invalid backend RPC final response")
                    return result["result"]
            except (BrokenPipeError, OSError, Empty) as exc:
                self._stop()
                raise ModelUnavailableError("Browser inference stopped or timed out") from exc
            except (ValueError, TypeError, KeyError) as exc:
                self._stop()
                raise ModelUnavailableError("Browser backend RPC validation failed") from exc

    def prepare(self):
        with self._lock:
            self._start()
            if not self._prepared:
                self._enhancement = self._preflight()
                self._prepared = True
        return self.health()

    def _preflight(self) -> EnhancementModel:
        """Prove ZipEnhancer by enhancing two generated lanes through the request path.

        The reply names the runtime's own build. The worker's separate ``prepare`` is not used: current
        Gold runtimes answer it for their local speech model, which this engine does not serve.
        """
        with tempfile.TemporaryDirectory(prefix="babel-enhancement-preflight-") as temporary:
            paths, outputs, tracks = {}, {}, []
            for index in (1, 2):
                field, audio = f"audio:{index}", _preflight_wav(index)
                paths[field] = Path(temporary) / f"original-{index}.wav"
                paths[field].write_bytes(audio)
                outputs[field] = Path(temporary) / f"enhanced-{index}.wav"
                tracks.append({"trackId": f"preflight:{index}", "speakerKey": f"preflight:{index}",
                               "trackLabel": "GPU preflight", "fieldName": field,
                               "sourceSha256": hashlib.sha256(audio).hexdigest(),
                               "sampleRate": 16000, "frameCount": 16000})
            # The engine is no client build; C-ENHANCE-1 makes the request fingerprint irrelevant.
            payload = EnhancementPayload.model_validate({"taskId": "backend-preflight", "tracks": tracks, "model": {
                "id": MODEL_ID, "sha256": "0" * 64, "sourceGraphSha256": SOURCE_GRAPH_SHA256}})
            result = self._enhance(payload, paths, outputs, lambda _update: None, None)
        return EnhancementModel(id=result.model, sha256=result.modelSha256, sourceGraphSha256=SOURCE_GRAPH_SHA256)

    def _require_timing_runtime(self):
        # A runtime built for another speech model only enhances here: it cannot produce this release's
        # timing, and the progress its transcription reports would stop the worker under healthy enhancement.
        if _runtime_release() != RELEASE_ID:
            raise ModelUnavailableError("This backend's runtime serves enhancement only, not timing or drafting")

    def transcribe(self, payload: DraftPayload, paths: dict[str, Path]) -> TranscriptionResponse:
        self._require_timing_runtime()
        if payload.options and payload.options.preprocessing not in {None, "raw"}:
            raise DraftInputError("C-denoise requires raw audio; denoising is used only for activity segmentation")
        if set(paths) != {track.lane for track in payload.tracks}:
            raise DraftInputError("Audio paths must match the declared lanes")
        with self._lock:
            self.prepare()
            result = TranscriptionResponse.model_validate(self._call("transcribe",
                payload=payload.model_dump(exclude_none=True),
                paths={track.fieldName: str(paths[track.lane].resolve()) for track in payload.tracks}))
            validate_punctuated_timing(result)
            return result

    def draft(self, timing: TranscriptionResponse, options: DraftOptions | None = None) -> DraftResponse:
        self._require_timing_runtime()
        try:
            validate_punctuated_timing(timing)
        except ValueError as exc:
            raise DraftInputError(str(exc)) from exc
        with self._lock:
            self.prepare()
            return DraftResponse.model_validate(self._call("draft",
                timing=timing.model_dump(exclude_none=True),
                options=options.model_dump(exclude_none=True) if options else None))

    def enhance(self, payload: EnhancementPayload, paths: dict[str, Path],
                outputs: dict[str, Path], on_progress) -> EnhancementResult:
        with self._lock:
            self.prepare()
            if (self._enhancement is None or payload.model.id != self._enhancement.id
                    or payload.model.sourceGraphSha256 != self._enhancement.sourceGraphSha256):
                raise DraftInputError("Requested enhancement model does not match the prepared backend")
            expected = {track.fieldName for track in payload.tracks}
            if set(paths) != expected or set(outputs) != expected:
                raise DraftInputError("Enhancement paths must match the declared tracks")
            return self._enhance(payload, paths, outputs, on_progress, self._enhancement.sha256)

    def _enhance(self, payload: EnhancementPayload, paths: dict[str, Path], outputs: dict[str, Path],
                 on_progress, backend_sha256: str | None) -> EnhancementResult:
        """One validated enhancement RPC; ``backend_sha256`` is the prepared build, None while proving it."""
        previous = None

        def progress(value):
            nonlocal previous
            update = EnhancementProgress.model_validate(value)
            update.validate_update(payload, previous)
            previous = update
            on_progress(update.model_dump())

        try:
            result = EnhancementResult.model_validate(self._call(
                "enhance", on_progress=progress, payload=payload.model_dump(exclude_none=True),
                paths={key: str(path.resolve()) for key, path in paths.items()},
                outputs={key: str(path.resolve()) for key, path in outputs.items()},
            ))
            if backend_sha256 is not None and result.modelSha256 != backend_sha256:
                raise ValueError("Backend result does not match its prepared implementation")
            result.validate_request(payload)
            for source, metadata in zip(payload.tracks, result.tracks, strict=True):
                path = outputs[source.fieldName]
                if path.stat().st_size != metadata.totalBytes:
                    raise ValueError("Incomplete backend audio")
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    while block := stream.read(COPY_BYTES):
                        digest.update(block)
                if digest.hexdigest() != metadata.wavSha256:
                    raise ValueError("Backend audio digest mismatch")
                _validate_wav(path, metadata, output=True)
            return result
        except (ValueError, OSError) as exc:
            self._stop()
            raise ModelUnavailableError("Backend enhancement result validation failed") from exc

    def health(self):
        ready = self._prepared and self._process is not None and self._process.poll() is None
        return {"ok": ready, "service": "c-denoise-webgpu-backend", "release": RELEASE_ID,
                "provider": "webgpu", "neuralCpuFallback": False,
                **({"enhancement": {**self._enhancement.model_dump(), "provider": "webgpu"}}
                   if ready and self._enhancement is not None else {})}

    def _stop(self):
        process, self._process = self._process, None
        self._prepared = False
        self._enhancement = None
        if process is not None:
            if process.stdin:
                process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            if process.stdout:
                process.stdout.close()

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()
