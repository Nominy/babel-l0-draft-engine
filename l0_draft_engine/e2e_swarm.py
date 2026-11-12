"""Shared-E2E donor contract and official-first routing, separate from legacy L0 semantics.

Swarm model protocol v2 (``babel-e2e-swarm-model-v2``), the current release:
- ``e2e-transcribe`` (timing) is CTC timing words from the release's shared encoder. Any worker whose
  descriptor matches the configured release's acoustic identity may serve it.
- ``e2e-draft`` (drafting) is LLM row text only. It is leased solely to workers whose descriptor also
  proves the release's LLM text decoder (``llm``), and every result must carry LLM execution evidence.
Protocol-v1 descriptors (``babel-shared-e2e-webgpu-v1``, CTC-text donors of Gold < 0.4.2) may be configured
as a legacy *timing-only* release: its donors time for clients that negotiate that release and never draft.
No path ever drafts with CTC text.
"""
from __future__ import annotations

import asyncio
from bisect import bisect_left
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from typing import Annotated, Literal

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.datastructures import UploadFile

from .http_common import check_content_length, copy_wav_upload, parse_request_id
from .schemas import (LANE_FIELD_RE, MAX_SPEAKER_LANES, DraftOptions, DraftPayload, DraftResponse, DraftRow,
                      TrackSpec, TranscriptionResponse, TranscriptionTrack)

OPERATIONS = frozenset(("e2e-transcribe", "e2e-draft"))
# Client discovery keeps its protocol: top-level fields describe timing; ``operations`` reports each operation.
DISCOVERY_PROTOCOL = "babel-shared-e2e-webgpu-v1"
TIMING_PIPELINE = "shared-encoder-learned-rows-v1"
LLM_PIPELINE = "shared-encoder-learned-rows-llm-v1"
SHA = r"^[a-f0-9]{64}$"
# Gold's literal-row markup (local-e2e-literal LEXER): `{{comments}}` and angle tags, which rendering strips or re-applies.
MARKUP = re.compile(r"\{\{[^{}]*\}\}|</?[^<>\r\n/][^<>\r\n]*>")
WORD = re.compile(r"\w+")

# Typed error codes of the drafting API (JSON ``code`` beside the human ``detail``).
LLM_DRAFTING_REQUIRED = "llm-drafting-required"
NO_LLM_DRAFTING_CAPACITY = "no-llm-drafting-capacity"
ORIGINAL_AUDIO_REQUIRED = "original-audio-required"
ORIGINAL_AUDIO_LANE_MISSING = "original-audio-lane-missing"


class E2EError(HTTPException):
    """An HTTP error whose JSON body also carries a stable machine ``code``."""

    def __init__(self, status_code: int, code: str, detail: str) -> None:
        super().__init__(status_code, detail)
        self.code = code


async def typed_error(_request: Request, exc: E2EError) -> JSONResponse:
    return JSONResponse({"detail": exc.detail, "code": exc.code}, status_code=exc.status_code)


class LlmTextDecoder(BaseModel):
    """The release's LLM row-text decoder: its declaration and every file it names."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    textDecoderSha256: str = Field(pattern=SHA)   # e2e/text-decoder.json
    graphSha256: str = Field(pattern=SHA)         # lfm3/decoder_q8f16.onnx
    externalDataSha256: str = Field(pattern=SHA)  # lfm3/decoder_q8f16.onnx_data
    textAssetsSha256: str = Field(pattern=SHA)    # lfm3/lfm3-text.json
    vocabSha256: str = Field(pattern=SHA)         # lfm3/lfm3-vocab.bin


class _Release(BaseModel):
    """A served model release: its id and the acoustic artifact hashes a worker must report executing."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    # Subclasses narrow `protocol`; declaring it first keeps every descriptor's serialized field order, which
    # timing input identities (and so already cached timings) depend on.
    protocol: str
    release: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
    checkpointSha256: str = Field(pattern=SHA)
    graphSha256: str = Field(pattern=SHA)
    sidecarSha256: str = Field(pattern=SHA)
    frontendSha256: str = Field(pattern=SHA)
    segmentationSha256: str = Field(pattern=SHA)

    def identity(self) -> dict:
        return self.model_dump(include={"checkpointSha256", "graphSha256", "sidecarSha256",
                                        "frontendSha256", "segmentationSha256"})

    def capability(self, *, drafting: bool) -> dict:
        """Discovery of this release; top-level fields describe its timing (`llm: false`)."""
        return {"ready": True, "protocol": DISCOVERY_PROTOCOL, "release": self.release,
                "provider": "webgpu", "audio": "original", "neuralCpuFallback": False,
                "llm": False, "e2e": self.identity(),
                "operations": self.operations(timing=True, drafting=drafting)}

    def operations(self, *, timing: bool, drafting: bool) -> dict:
        raise NotImplementedError

    def matches_report(self, report: object) -> bool:
        """An official backend admitted for timing: this release's exact acoustic identity, CTC timing."""
        if (not isinstance(report, dict) or report.get("ready") is not True
                or report.get("neuralCpuFallback") is not False or report.get("llm") is not False
                or ("privateValidation" in report and report["privateValidation"] is not False)):
            return False
        expected = self.capability(drafting=False)
        if any(report.get(key) != expected[key] for key in
               ("protocol", "release", "provider", "audio")):
            return False
        model = report.get("e2e")
        return isinstance(model, dict) and all(model.get(k) == v for k, v in expected["e2e"].items())


class E2EModel(_Release):
    """The current release (protocol v2): timing, and LLM drafting when ``llm`` is configured."""
    protocol: Literal["babel-e2e-swarm-model-v2"]
    llm: LlmTextDecoder | None

    def timing(self) -> E2EModel:
        """The descriptor of a timing-only worker of this release."""
        return self.model_copy(update={"llm": None})

    def operations(self, *, timing: bool, drafting: bool) -> dict:
        return {"e2e-transcribe": {"ready": timing, "llm": False},
                "e2e-draft": {"ready": drafting and self.llm is not None, "llm": True,
                              **({"textDecoder": self.llm.model_dump()} if self.llm else {})}}


class LegacyE2EModel(_Release):
    """A protocol-v1 (CTC-text) release, served for timing only: drafting is never offered on it."""
    protocol: Literal["babel-shared-e2e-webgpu-v1"]
    decoderSha256: str = Field(pattern=SHA)  # e2e/decoder.json: the CTC decode its timing records bind

    def operations(self, *, timing: bool, drafting: bool) -> dict:
        return {"e2e-transcribe": {"ready": timing, "llm": False}, "e2e-draft": {"ready": False, "llm": True}}

    def capability(self, *, drafting: bool) -> dict:
        return {**super().capability(drafting=drafting), "resources": {"e2e/decoder.json": self.decoderSha256}}

    def matches_report(self, report: object) -> bool:
        resources = report.get("resources") if isinstance(report, dict) else None
        return (super().matches_report(report) and isinstance(resources, dict)
                and resources.get("e2e/decoder.json") == self.decoderSha256)


ReleaseModel = Annotated[E2EModel | LegacyE2EModel, Field(discriminator="protocol")]


def serves(worker: E2EModel | LegacyE2EModel | None, operation: str, model: E2EModel | LegacyE2EModel) -> bool:
    """Timing needs the release's acoustic identity; drafting also needs the current release's proved LLM
    text decoder. A legacy (CTC-text) release is timing-only."""
    if isinstance(model, LegacyE2EModel):
        return operation == "e2e-transcribe" and worker == model
    if not isinstance(worker, E2EModel):
        return False
    if operation == "e2e-draft":
        return model.llm is not None and worker == model
    return worker.timing() == model.timing()


def _distinct_originals(tracks: list[TrackSpec]) -> None:
    if (len({t.lane for t in tracks}) != len(tracks)
            or len({t.fieldName for t in tracks}) != len(tracks)
            or any(not LANE_FIELD_RE.fullmatch(t.fieldName) for t in tracks)):
        raise ValueError("shared E2E requires distinct original lanes and audio fields")


# The learned segmentation head reads one peer lane; 3+ lanes need the client's explicit peer rule
# (Gold "3+ speaker drafts"): "silent" times each lane with no peer, "loudest" with the per-frame loudest other lane.
PAIR_LANES = 2
MultiPeer = Literal["silent", "loudest"]


def multi_peer_required(lanes: int) -> str:
    return (f"This task has {lanes} speakers. Gold’s timestamp model works with at most {PAIR_LANES} speakers per task "
            "while “3+ speaker drafts” is off in Gold settings.")


def _pair_lanes_carry_no_peer_rule(model):
    """One or two lanes never carry a peer rule, so their requests, leases and cache keys stay as before."""
    if model.tracks is not None and len(model.tracks) <= PAIR_LANES:
        model.multiPeer = None
    return model


class E2EUpload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    taskId: str = Field(min_length=1, max_length=256)
    tracks: list[TrackSpec] = Field(min_length=1, max_length=MAX_SPEAKER_LANES)
    multiPeer: MultiPeer | None = None

    @model_validator(mode="after")
    def identity(self):
        DraftPayload.valid_task_id(self.taskId)
        _distinct_originals(self.tracks)
        return _pair_lanes_carry_no_peer_rule(self)


class E2EDraftBody(BaseModel):
    """A drafting request. ``text: "llm"`` accepts LLM rows; ``tracks`` declares re-sent Original audio."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    taskId: str = Field(min_length=1, max_length=256)
    text: Literal["llm"] | None = None
    tracks: list[TrackSpec] | None = Field(default=None, min_length=1, max_length=MAX_SPEAKER_LANES)
    options: DraftOptions | None = None
    multiPeer: MultiPeer | None = None

    @model_validator(mode="after")
    def identity(self):
        DraftPayload.valid_task_id(self.taskId)
        if self.tracks is not None:
            _distinct_originals(self.tracks)
        return _pair_lanes_carry_no_peer_rule(self)


class E2ETrackSpec(TrackSpec):
    sourceSha256: str = Field(pattern=SHA)
    bytes: int = Field(ge=44, le=240 * 1024 * 1024, strict=True)


class E2EPayload(E2EUpload):
    e2eModel: ReleaseModel
    tracks: list[E2ETrackSpec] = Field(min_length=1, max_length=MAX_SPEAKER_LANES)
    timing: dict | None = None
    # A draft lease carries either Original audio or this task's earlier LLM row text (render only).
    draftText: dict | None = None
    options: DraftOptions | None = None


class E2ETrack(TranscriptionTrack):
    e2e: dict


class E2ETiming(TranscriptionResponse):
    tracks: list[E2ETrack] = Field(min_length=1, max_length=MAX_SPEAKER_LANES)


class E2EDraft(DraftResponse):
    rows: list[DraftRow] = Field(default_factory=list)


class E2EDraftResult(E2EDraft):
    """A worker's draft: the rows and the LLM row text they were rendered from."""
    draftText: E2ETiming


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


def input_identity(task_id: str, tracks: list[E2ETrackSpec], model: E2EModel | LegacyE2EModel,
                   multi_peer: str | None = None) -> str:
    """The timing input identity: task, declared Original audio, model and, for 3+ lanes, the peer rule (one or two
    lanes serialize as earlier deployments did, so their cached timings stay valid)."""
    payload = E2EPayload(taskId=task_id, tracks=tracks, e2eModel=model, multiPeer=multi_peer)
    exclude = {"draftText"} if payload.multiPeer else {"draftText", "multiPeer"}
    return hashlib.sha256(payload.model_dump_json(exclude=exclude).encode()).hexdigest()


def bind_to_timing(timed: list[E2ETrackSpec], uploaded: list[E2ETrackSpec],
                   paths: dict[str, Path]) -> tuple[list[E2ETrackSpec], dict[str, Path]]:
    """Re-sent Original audio bound to the timing's lanes: each timed lane's upload, in the timing's order and under
    its field name. The client numbers fields by the lanes it captured now, which can differ from timing time (a lane
    then missing, another order); lanes the timing lacks are not drafted. Result validation then binds the draft's
    PCM to the timing's per-lane digests."""
    by_lane = {track.lane: track for track in uploaded}
    missing = [track.lane for track in timed if track.lane not in by_lane]
    if missing:
        raise E2EError(409, ORIGINAL_AUDIO_LANE_MISSING,
                       "This task was timed with Original audio of " + ", ".join(f"'{t.lane}'" for t in timed)
                       + "; the re-sent audio lacks " + ", ".join(f"'{lane}'" for lane in missing)
                       + ". Play the task audio so every timed speaker is captured, then draft again.")
    return ([by_lane[t.lane].model_copy(update={"fieldName": t.fieldName}) for t in timed],
            {t.fieldName: paths[by_lane[t.lane].fieldName] for t in timed})


def _check_execution(models: dict, model: E2EModel | LegacyE2EModel, llm: bool) -> None:
    execution, e2e = models.get("execution"), models.get("e2e")
    if (models.get("release") != model.release or not isinstance(execution, dict)
            or execution.get("provider") != "webgpu" or execution.get("observedNeuralCpuFallback") is not False
            or not isinstance(e2e, dict) or e2e.get("audio") != "original" or e2e.get("llm") is not llm):
        raise ValueError("shared E2E result has incompatible execution evidence")
    executed_model = execution.get("model")
    if not isinstance(executed_model, dict) or any(
            executed_model.get(key) != value for key, value in model.identity().items()):
        raise ValueError("shared E2E model identity differs")
    if llm:
        declared, ran = e2e.get("textDecoder"), execution.get("textDecoder")
        if (not isinstance(model, E2EModel) or model.llm is None or not isinstance(declared, dict) or not isinstance(ran, dict)
                or declared.get("sha256") != model.llm.textDecoderSha256
                or ran.get("declarationSha256") != model.llm.textDecoderSha256 or ran.get("provider") != "webgpu"
                or type(ran.get("runs")) is not int or ran["runs"] < 0):
            raise ValueError("shared E2E draft lacks LLM text decoder execution evidence")


def _check_records(result: E2ETiming, job, *, pipeline: str, decode_config: str | None) -> None:
    model = job.payload.e2eModel
    if result.taskId != job.payload.taskId or [track.lane for track in result.tracks] != [
            track.lane for track in job.payload.tracks]:
        raise ValueError("shared E2E task/lane ownership differs")
    ids = set()
    for track in result.tracks:
        record = track.e2e
        if (record.get("releaseId") != model.release or record.get("graphSha256") != model.graphSha256
                or not isinstance(record.get("decodeConfigSha256"), str)
                or decode_config is not None and record["decodeConfigSha256"] != decode_config
                or record.get("pipeline") != pipeline
                or not isinstance(record.get("segments"), list)
                or len(record["segments"]) != len(track.segments)):
            raise ValueError("shared E2E decode record differs")
        previous = 0
        for segment in track.segments:
            if segment.sampleRate != track.sampleRate or segment.startSample < previous or segment.id in ids:
                raise ValueError("invalid shared E2E segment clock or identity")
            ids.add(segment.id)
            previous = segment.endSample


def _llm_rows(track: E2ETrack) -> tuple[dict[str, str | None], list[tuple[str, int, int]]]:
    """An LLM lane's learned-row texts by segment id and its chunks as (text, first token, token count). Each chunk's
    words must be its own text's verbatim surfaces, in order, and the lane's tokens exactly those words."""
    texts: dict[str, str | None] = {}
    chunks: list[tuple[str, int, int]] = []
    token = 0
    for segment, entry in zip(track.segments, track.e2e["segments"], strict=True):
        found = entry.get("chunks") if isinstance(entry, dict) else None
        if not isinstance(found, list) or len(found) > 1:
            raise ValueError("LLM learned row chunk count")
        texts[segment.id] = None
        for chunk in found:
            text, units = chunk.get("text"), chunk.get("units")
            if not isinstance(text, str) or not isinstance(units, list):
                raise ValueError("LLM learned row without text")
            cursor = 0
            for unit in units:
                surface = unit.get("text") if isinstance(unit, dict) else None
                at = text.find(surface, cursor) if isinstance(surface, str) and surface else -1
                if at < 0 or token >= len(track.tokens) or track.tokens[token].text != surface:
                    raise ValueError("LLM learned row words are not its own text")
                cursor, token = at + len(surface), token + 1
            texts[segment.id] = text
            chunks.append((text, token - len(units), len(units)))
    if token != len(track.tokens):
        raise ValueError("LLM lane words are not its learned rows' words")
    return texts, chunks


def _word_chars(text: str) -> str:
    """Word characters of rendered text: markup (`{{comments}}`, angle tags) and spacing/punctuation dropped."""
    return "".join(WORD.findall(MARKUP.sub("", text)))


def _check_row_texts(result: E2EDraftResult, preserved: bool) -> None:
    """Rows must be Gold's rendering of the LLM row text (renderTimingRows): a whole learned row is its exact LLM
    text; a preserved interval renders the LLM words whose midpoints fall in [start, end) per learned row (the whole
    row text when all its words fall inside), so its word characters equal theirs."""
    lanes = {track.lane: (track, *_llm_rows(track)) for track in result.draftText.tracks}
    for row in result.rows:
        track, texts, chunks = lanes[row.lane]
        if not preserved:
            if texts.get(row.id) != row.text:
                raise ValueError("draft row text is not its LLM learned row text")
            continue
        midpoints = [(token.startSeconds + token.endSeconds) / 2 for token in track.tokens]
        start, end = bisect_left(midpoints, row.startSeconds), bisect_left(midpoints, row.endSeconds)
        expected = []
        for text, first, count in chunks:
            low, high = max(start, first), min(end, first + count)
            if low < high:
                expected.append(_word_chars(text) if (low, high) == (first, first + count)
                                else "".join(_word_chars(token.text) for token in track.tokens[low:high]))
        if _word_chars(row.text) != "".join(expected):
            raise ValueError("preserved draft row text is not its LLM words")


def validate_result(job, value: dict) -> E2ETiming | E2EDraftResult:
    json.dumps(value, allow_nan=False)
    model = job.payload.e2eModel
    lanes = [track.lane for track in job.payload.tracks]
    if job.operation == "e2e-transcribe":
        result = E2ETiming.model_validate(value)
        _check_execution(result.models, model, llm=False)
        # Legacy (v1) timing records bind its CTC decode configuration; current ones their own CTC timing decode.
        _check_records(result, job, pipeline=TIMING_PIPELINE,
                       decode_config=model.decoderSha256 if isinstance(model, LegacyE2EModel) else None)
        # Preserve declared Original identities for subsequent donor drafting, never the owner's bearer.
        result.accessToken = None
        result.models = {**result.models, "swarmInput": [track.model_dump() for track in job.payload.tracks],
                         **({"swarmMultiPeer": job.payload.multiPeer} if job.payload.multiPeer else {})}
        return result
    result = E2EDraftResult.model_validate(value)
    draft_text = result.draftText
    if not isinstance(model, E2EModel) or model.llm is None:
        raise ValueError("drafting is LLM row text of the current release only")
    _check_execution(draft_text.models, model, llm=True)
    _check_records(draft_text, job, pipeline=LLM_PIPELINE, decode_config=model.llm.textDecoderSha256)
    timed = {track["lane"]: track["pcmSha256"] for track in job.payload.timing["tracks"]}
    if any(timed.get(track.lane) != track.pcmSha256 for track in draft_text.tracks):
        raise ValueError("LLM row text belongs to different Original audio than the timing")
    if draft_text.models["execution"]["textDecoder"]["runs"] == 0 and any(track.segments for track in draft_text.tracks):
        raise ValueError("LLM text decoder never ran on these rows")
    if job.payload.draftText is not None and draft_text.model_dump(exclude={"accessToken"}) != \
            E2ETiming.model_validate(job.payload.draftText).model_dump(exclude={"accessToken"}):
        raise ValueError("render-only draft changed its LLM row text")
    if result.models != draft_text.models or result.summary.get("taskId") != job.payload.taskId:
        raise ValueError("shared E2E draft is not this task's LLM row text")
    result.validate_rows(lanes)
    preserved = job.payload.options.preserveRows if job.payload.options else None
    if preserved is not None:
        expected = {row.rowId: row for row in preserved}
        if len(result.rows) != len(expected) or any(row.id not in expected or
                (row.lane, row.startSeconds, row.endSeconds) !=
                (expected[row.id].speakerKey, expected[row.id].startSeconds, expected[row.id].endSeconds)
                for row in result.rows):
            raise ValueError("shared E2E draft changed preserved rows")
    _check_row_texts(result, preserved=preserved is not None)
    return result


def mount_routes(service, state, settings, transport):
    # Imported after coordinator classes exist; the replacement uses the same lease registry.
    from .coordinator import Job, TimingCache, _access_token, _timing_key, _token_digest, until_disconnect

    service.add_exception_handler(E2EError, typed_error)
    cache = TimingCache(settings.cache_dir, settings.cache_max_bytes,
                        response_model=E2ETiming, release_id=None, namespace="e2e-v2")
    # LLM row text of a task, bound to its owner and timing input; later drafts render without audio.
    draft_text_cache = TimingCache(settings.cache_dir, settings.cache_max_bytes,
                                   response_model=E2ETiming, release_id=None, namespace="e2e-llm-v2")
    flights: dict[tuple[str, str], tuple[str, asyncio.Future]] = {}

    # Discovery without a release pin (Gold < 0.4.2) is answered with the first ready of these: the legacy
    # timing-only release (what those clients timed with), then the current release.
    releases = [model for model in (settings.e2e_legacy_model, settings.e2e_model) if model is not None]

    def admitted(request: Request, *, discovery=False) -> E2EModel | LegacyE2EModel | None:
        """The release the request negotiated; None only for unpinned discovery."""
        if settings.e2e_model is None:
            raise HTTPException(503, "shared E2E is not configured on this coordinator")
        release = request.headers.get("x-babel-e2e-release")
        if discovery and release is None:
            return None
        for model in releases:
            if model.release == release:
                return model
        raise HTTPException(426, "negotiate a served shared E2E release before upload")

    def headers(model: E2EModel | LegacyE2EModel, token: str | None = None, request_id: str | None = None):
        result = {"X-Babel-E2E-Release": model.release}
        if settings.e2e_remote_key:
            result["X-Babel-Remote-Key"] = settings.e2e_remote_key
        if token is not None:
            result["Authorization"] = f"Bearer {token}"
        if request_id is not None:
            result["X-Babel-Request-Id"] = request_id
        return result

    def idle_worker(operation: str, model: E2EModel | LegacyE2EModel) -> bool:
        state.prune()
        return any(worker.job_id is None and operation in worker.operations
                   and serves(worker.e2e_model, operation, model) for worker in state.workers.values())

    async def compatible_backends(model: E2EModel | LegacyE2EModel):
        for base in state.ordered_backends("e2e-transcribe", settings.e2e_backend_urls):
            try:
                response = await transport.get(f"{base}/v1/e2e/capabilities", headers=headers(model), timeout=2.0)
                if response.is_success:
                    report = response.json()
                    if model.matches_report(report):
                        yield base, report
            except (httpx.TransportError, ValueError):
                continue

    async def release_report(model: E2EModel | LegacyE2EModel) -> dict | None:
        drafting = idle_worker("e2e-draft", model)
        async for _base, report in compatible_backends(model):
            # Preserve the actual upstream provenance for already-installed clients; official
            # backends time only, so drafting readiness is this coordinator's LLM swarm.
            return {**report, "operations": model.operations(timing=True, drafting=drafting)}
        if idle_worker("e2e-transcribe", model):
            return model.capability(drafting=drafting)
        return None

    @service.get("/v1/e2e/capabilities")
    async def capabilities(request: Request):
        requested = admitted(request, discovery=True)
        reports = {model.release: await release_report(model) for model in releases}
        chosen = requested or next((model for model in releases if reports[model.release]), None)
        report = reports[chosen.release] if chosen else None
        if report is None:
            raise HTTPException(503, "no ready compatible official or swarm L0 replacement is available")
        # Every served release with its per-operation readiness, whichever release the top level describes.
        return {**report, "releases": {model.release: (reports[model.release] or {}).get("operations")
                                       or model.operations(timing=False, drafting=False) for model in releases}}

    async def official(job, token: str, deadline: float):
        """Official backends serve timing only; drafting is LLM swarm work."""
        async for base, _report in compatible_backends(job.payload.e2eModel):
            remaining = min(settings.backend_timeout_seconds, deadline - time.monotonic())
            if remaining <= 0:
                return None
            job.backend_url = base
            started = time.perf_counter()
            try:
                async with asyncio.timeout(remaining):
                    payload = {"taskId": job.payload.taskId, "tracks": [
                        {"lane": track.lane, "fieldName": track.fieldName} for track in job.payload.tracks],
                        **({"multiPeer": job.payload.multiPeer} if job.payload.multiPeer else {})}
                    with ExitStack() as streams:
                        response = await transport.post(f"{base}/v1/e2e/transcribe", files=job.upload_files(streams),
                            data={"payload": json.dumps(payload)}, headers=headers(job.payload.e2eModel, token, job.request_id),
                            timeout=remaining)
                if response.is_success:
                    result = validate_result(job, response.json())
                    state.record_backend_success(job, base, time.perf_counter() - started)
                    return result
                refusal = response.json() if response.status_code == 422 else None
                if isinstance(refusal, dict) and isinstance(refusal.get("detail"), str):
                    # The release's runtime refused this input (e.g. more speakers than its timing model reads); every
                    # backend and donor of the release would, so the owner gets that reason instead of another attempt.
                    raise HTTPException(422, refusal["detail"])
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except (httpx.TransportError, TimeoutError) as exc:
                # An admitted POST can outlive its connection. Reconcile a completed
                # transcription, but never duplicate uncertain GPU work on a donor.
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
            if job.operation == "e2e-transcribe":
                result = await official(job, token, state.official_deadline(deadline))
                if result is not None:
                    return result
            try:
                result = await state.swarm_result(job, deadline)
            except asyncio.TimeoutError:
                result = None
            if result is None:
                raise HTTPException(503, "no compatible swarm worker completed the L0 replacement request")
            return result
        completed = False
        try:
            result = await until_disconnect(request, execute(), "L0 replacement owner disconnected")
            completed = True
            return result
        finally:
            state.retire(job, completed=completed)
            async with job.io_lock:
                pass

    async def receive_originals(request: Request, directory: Path, schema):
        """The declared Original audio fields of a multipart request, copied and identified."""
        form = await request.form()
        try:
            if len(form.getlist("payload")) != 1 or not isinstance(form.get("payload"), str):
                raise HTTPException(422, "one shared E2E payload is required")
            try:
                body = schema.model_validate_json(form["payload"])
            except ValidationError as exc:
                raise HTTPException(422, "invalid shared E2E upload") from exc
            if not body.tracks:
                raise HTTPException(422, "Original audio requires its declared tracks")
            if len(body.tracks) > PAIR_LANES and body.multiPeer is None:
                raise HTTPException(422, multi_peer_required(len(body.tracks)))
            fields = [key for key, _ in form.multi_items() if key != "payload"]
            if len(fields) != len(body.tracks) or set(fields) != {track.fieldName for track in body.tracks}:
                raise HTTPException(422, "exactly the declared Original audio fields are required")
            paths, tracks = {}, []
            for index, track in enumerate(body.tracks):
                file = form[track.fieldName]
                if not isinstance(file, UploadFile):
                    raise HTTPException(422, "Original audio must be a file")
                destination = directory / f"original-{index}.wav"
                digest = await copy_wav_upload(file, destination, settings.max_track_bytes, settings.max_audio_seconds)
                paths[track.fieldName] = destination
                tracks.append(E2ETrackSpec(**track.model_dump(), sourceSha256=digest, bytes=destination.stat().st_size))
        finally:
            await form.close()
        return body, tracks, paths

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
    async def draft(request: Request):
        model, token = admitted(request), _access_token(request)
        if isinstance(model, LegacyE2EModel):
            raise E2EError(426, LLM_DRAFTING_REQUIRED, "Remote drafting uses only the LLM text model of release "
                           f"{settings.e2e_model.release}. Update Gold Drafting to draft remotely.")
        multipart = request.headers.get("content-type", "").lower().startswith("multipart/form-data")
        if multipart:
            check_content_length(request, settings.max_request_bytes)
        state.admit(retry_after=False)
        try:
            with tempfile.TemporaryDirectory(prefix="babel-shared-e2e-draft-") as directory:
                if multipart:
                    body, uploaded, paths = await receive_originals(request, Path(directory), E2EDraftBody)
                else:
                    try:
                        body = E2EDraftBody.model_validate_json(await request.body())
                    except ValidationError as exc:
                        raise HTTPException(422, "invalid shared E2E draft request") from exc
                    if body.tracks is not None:
                        raise HTTPException(422, "declared tracks require their Original audio fields")
                    uploaded, paths = None, {}
                if body.text != "llm":
                    raise E2EError(426, LLM_DRAFTING_REQUIRED,
                                   "Remote drafting uses only the LLM text model. Update Gold Drafting to draft remotely.")
                if not idle_worker("e2e-draft", model):
                    raise E2EError(503, NO_LLM_DRAFTING_CAPACITY,
                                   "No volunteer with the LLM text model is available for remote drafting right now.")
                timing = owned_timing(body.taskId, token, model)
                if body.options and body.options.preprocessing not in (None, "raw"):
                    raise HTTPException(422, "shared E2E only accepts Original audio")
                try:
                    tracks = [E2ETrackSpec.model_validate(track) for track in timing.models["swarmInput"]]
                    if body.options and body.options.preserveRows:
                        rows, lanes = body.options.preserveRows, {track.lane for track in tracks}
                        if len({row.rowId for row in rows}) != len(rows) or any(row.speakerKey not in lanes for row in rows):
                            raise ValueError("invalid preserved row identities")
                except (ValueError, KeyError) as exc:
                    raise HTTPException(422, "invalid shared E2E draft request") from exc
                if uploaded is not None:
                    uploaded, paths = bind_to_timing(tracks, uploaded, paths)
                # The draft encodes (and is cached) under the peer rule its timing used.
                multi_peer = timing.models.get("swarmMultiPeer")
                identity = input_identity(body.taskId, tracks, model, multi_peer)
                draft_text = None if uploaded is not None else draft_text_cache.get(body.taskId, token, identity)
                if uploaded is None and draft_text is None:
                    raise E2EError(428, ORIGINAL_AUDIO_REQUIRED,
                                   "Send this task's Original audio to generate its LLM row text.")
                payload = E2EPayload(taskId=body.taskId, tracks=uploaded or tracks, e2eModel=model, multiPeer=multi_peer,
                                     timing=timing.model_dump(exclude={"accessToken"}),
                                     draftText=draft_text.model_dump(exclude={"accessToken"}) if draft_text else None,
                                     options=body.options)
                job = Job(parse_request_id(request), "e2e-draft", payload, paths=paths, owner_digest=_token_digest(token))
                result = await dispatch(job, token, request)
                if draft_text is None:
                    try:
                        draft_text_cache.put(result.draftText, token, identity)
                    except ValueError:
                        pass  # Beyond the cache budget: this draft stands; the next one re-sends audio.
                return result.model_dump(exclude_none=True, exclude={"draftText"})
        finally:
            state.inflight -= 1

    @service.post("/v1/e2e/transcribe")
    async def transcribe(request: Request):
        model, token = admitted(request), _access_token(request)
        request_id = parse_request_id(request)
        check_content_length(request, settings.max_request_bytes)
        state.admit(retry_after=False)
        try:
            with tempfile.TemporaryDirectory(prefix="babel-shared-e2e-") as directory:
                upload, tracks, paths = await receive_originals(request, Path(directory), E2EUpload)
                payload = E2EPayload(taskId=upload.taskId, tracks=tracks, e2eModel=model, multiPeer=upload.multiPeer)
                identity = input_identity(upload.taskId, tracks, model, upload.multiPeer)
                cached = cache.get(payload.taskId, token, identity)
                if cached is not None and cached.models.get("release") == model.release:
                    return cached.model_dump(exclude_none=True)
                # A cached timing of other input is replaced, never pinned forever: an older release's, or Original
                # audio the owner has since re-captured (e.g. with a lane that was missing at timing time).
                key = _timing_key(payload.taskId, token)
                if key in flights:
                    existing, future = flights[key]
                    if existing != identity:
                        raise HTTPException(409, "task already has different in-flight Original input")
                    try:
                        result = await asyncio.wait_for(asyncio.shield(future), settings.request_timeout_seconds)
                    except asyncio.TimeoutError as exc:
                        raise HTTPException(503, "shared E2E request timed out") from exc
                    if result is None:
                        raise HTTPException(503, "shared E2E request failed")
                    return result.model_copy(update={"accessToken": token}).model_dump(exclude_none=True)
                future = asyncio.get_running_loop().create_future()
                flights[key] = (identity, future)
                try:
                    job = Job(request_id, "e2e-transcribe", payload, paths=paths, owner_digest=key[1])
                    result = await dispatch(job, token, request)
                    try:
                        cache.put(result, token, identity)
                    except ValueError as exc:
                        raise HTTPException(503, "shared E2E timing exceeds cache capacity") from exc
                    future.set_result(result)
                    return result.model_copy(update={"accessToken": token}).model_dump(exclude_none=True)
                finally:
                    if not future.done():
                        future.set_result(None)
                    flights.pop(key, None)
        finally:
            state.inflight -= 1
