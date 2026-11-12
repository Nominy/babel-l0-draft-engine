from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
import gc
import logging
import math
import re
import sys
import tempfile
import threading
import time
import uuid
import wave
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .pipeline import (
    AudioTrack,
    EngineError as L0EngineError,
    Segment,
    _apply_backchannel_prior,
    prepare_track,
    segment_track,
)

from .config import Settings
from .gigaam_asr import GigaAMRecognizer
from .l2 import PunctuationFormatter
from .schemas import (
    DraftOptions,
    DraftPayload,
    DraftResponse,
    DraftRow,
    PreserveRow,
    TimingSegment,
    TranscriptionResponse,
    TranscriptionToken,
    TranscriptionTrack,
)

ROW_NAMESPACE = uuid.UUID("54057e89-dfb6-5f31-925d-6119e48bdac4")
TOKEN_NAMESPACE = uuid.UUID("a7517066-1d3b-52f5-a6f9-6a38a59ffde7")
MARKUP_RE = re.compile(r"\[[^\[\]\r\n]+\]|</?[^<>\r\n]+>|\{[^{}\r\n]+\}")
logger = logging.getLogger(__name__)


class DraftInputError(ValueError):
    """Raised when audio or cached timing cannot produce trustworthy draft rows."""


class ModelUnavailableError(RuntimeError):
    """Raised when a configured local model cannot be loaded or executed."""


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    surface: str


@dataclass(frozen=True)
class RowCandidate:
    segment: Segment
    words: tuple[str, ...]
    fallback_text: str | None = None
    preserved: PreserveRow | None = None


def _initialize(factory: Callable[[], Any], label: str) -> Any:
    try:
        return factory()
    except Exception as exc:
        raise ModelUnavailableError(f"cannot initialize {label}: {exc}") from exc



class DraftEngine:
    """Lazy, cached local ASR/L2 engine with one serialized inference lane."""

    def __init__(
        self,
        settings: Settings,
        *,
        asr_factory: Callable[[], Any] | None = None,
        formatter_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._asr_factory = asr_factory or self._load_asr
        self._formatter_factory = formatter_factory or self._load_formatter
        self._asr: Any | None = None
        self._formatter: Any | None = None
        self._gpu_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._active_sessions = 0
        self._closed = False
        self._idle_timer: threading.Timer | None = None
        self._idle_generation = 0

    def _cancel_idle_timer(self) -> None:
        self._idle_generation += 1
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    @contextmanager
    def model_session(self) -> Iterator[None]:
        """Keep models resident through upload, queueing, and inference."""
        with self._state_lock:
            if self._closed:
                raise RuntimeError("engine is closed")
            self._cancel_idle_timer()
            self._active_sessions += 1
        try:
            yield
        finally:
            with self._state_lock:
                self._active_sessions -= 1
                if self._active_sessions == 0:
                    if self._closed:
                        self._unload_models()
                    elif (
                        self.settings.model_idle_seconds > 0
                        and (self._asr is not None or self._formatter is not None)
                    ):
                        timer = threading.Timer(
                            self.settings.model_idle_seconds,
                            self._evict_idle_models,
                            args=(self._idle_generation,),
                        )
                        timer.daemon = True
                        self._idle_timer = timer
                        timer.start()

    def _evict_idle_models(self, generation: int) -> None:
        with self._state_lock:
            if (
                self._closed
                or self._active_sessions
                or generation != self._idle_generation
            ):
                return
            self._idle_timer = None
            self._unload_models()

    def _unload_models(self) -> None:
        # Caller holds the state lock; inference releases GPU before session exit.
        with self._gpu_lock:
            if self._asr is None and self._formatter is None:
                return
            self._asr = None
            self._formatter = None
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None:
                if (
                    self.settings.device == "mps"
                    and torch.backends.mps.is_available()
                ):
                    torch.mps.empty_cache()
                elif self.settings.device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            logger.info("Unloaded idle inference models from %s", self.settings.device)

    def close(self) -> None:
        """Reject new sessions and release models once accepted work finishes."""
        with self._state_lock:
            self._closed = True
            self._cancel_idle_timer()
            if self._active_sessions == 0:
                self._unload_models()

    def _load_asr(self) -> Any:
        return GigaAMRecognizer(self.settings.gigaam_model_path, self.settings.device)

    def _load_formatter(self) -> PunctuationFormatter:
        return PunctuationFormatter(
            self.settings.punctuation_model_path,
            self.settings.device,
            self.settings.punctuation_chunk_words,
        )

    def _get_asr(self) -> Any:
        if self._asr is None:
            self._asr = _initialize(self._asr_factory, "GigaAM")
        return self._asr

    def _get_formatter(self) -> Any:
        if self._formatter is None:
            self._formatter = _initialize(self._formatter_factory, "punctuation model")
        return self._formatter

    def _asr_cached(self) -> bool:
        reference = str(self.settings.gigaam_model_path)
        if Path(reference).is_file():
            return True
        return reference == "v3_ctc" and (
            Path.home() / ".cache" / "gigaam" / "v3_ctc.ckpt"
        ).is_file()

    def _punctuation_cached(self) -> bool:
        path = Path(str(self.settings.punctuation_model_path))
        if not path.is_dir():
            return False
        metadata_present = all(
            (path / name).is_file() for name in ("config.json", "tokenizer.json")
        )
        weights_present = (path / "model.safetensors").is_file() or (
            path / "pytorch_model.bin"
        ).is_file()
        return metadata_present and weights_present

    def _asr_configured(self) -> bool:
        reference = str(self.settings.gigaam_model_path)
        path = Path(reference)
        return path.is_file() if path.is_absolute() or path.suffix == ".ckpt" else True

    def _punctuation_configured(self) -> bool:
        reference = str(self.settings.punctuation_model_path)
        path = Path(reference)
        return path.is_dir() if path.is_absolute() or reference.startswith(".") else True

    def model_summary(self) -> dict[str, object]:
        asr_reference = str(self.settings.gigaam_model_path)
        punctuation_reference = str(self.settings.punctuation_model_path)
        return {
            "asr": {
                "name": asr_reference,
                "device": self.settings.device,
                "dtype": "float32",
                "encoder_autocast_dtype": (
                    None if self.settings.device == "cpu" else "float16"
                ),
                "loaded": self._asr is not None,
                "cached": self._asr_cached(),
                "checkpoint": Path(asr_reference).name,
            },
            "l2": {
                "name": punctuation_reference,
                "device": self.settings.device,
                "dtype": self.settings.punctuation_dtype,
                "loaded": (
                    self._formatter is not None
                    and bool(getattr(self._formatter, "loaded", True))
                ),
                "cached": self._punctuation_cached(),
            },
        }

    def health(self) -> dict[str, object]:
        models = self.model_summary()
        runtimes_available = all(
            find_spec(module) is not None
            for module in ("numpy", "soundfile", "torch", "transformers")
        )
        device_available = False
        if runtimes_available:
            try:
                import torch

                if self.settings.device == "mps":
                    device_available = torch.backends.mps.is_available()
                elif self.settings.device == "cuda":
                    device_available = torch.cuda.is_available()
                else:
                    device_available = self.settings.device == "cpu"
            except Exception:
                device_available = False
        return {
            "ok": (
                runtimes_available
                and device_available
                and self._asr_configured()
                and self._punctuation_configured()
            ),
            "device": self.settings.device,
            "models": models,
        }

    def _transcribe_lane(
        self,
        model: Any,
        track: AudioTrack,
        segments: Sequence[Segment],
    ) -> list[Word]:
        words: list[Word] = []
        try:
            with wave.open(track.derived_path, "rb") as source:
                if (
                    source.getnchannels() != 1
                    or source.getsampwidth() != 2
                    or source.getframerate() != track.sample_rate
                    or source.getnframes() != track.frame_count
                ):
                    raise L0EngineError(
                        f"prepared audio metadata changed before ASR for {track.lane}"
                    )
                with tempfile.TemporaryDirectory(prefix=f"babel-{track.lane}-s2-") as temporary:
                    for index, segment in enumerate(segments):
                        source.setpos(segment.start_sample)
                        pcm = source.readframes(segment.end_sample - segment.start_sample)
                        segment_path = Path(temporary) / f"{index:06d}.wav"
                        with wave.open(str(segment_path), "wb") as destination:
                            destination.setnchannels(1)
                            destination.setsampwidth(2)
                            destination.setframerate(track.sample_rate)
                            destination.writeframes(pcm)

                        offset = segment.start_seconds
                        # GigaAM ends the final frame at length/rate/frames*frames, which
                        # can exceed the segment end by float error; snap within half a sample.
                        end_limit = segment.end_seconds + 0.5 / track.sample_rate
                        for word in model.transcribe(segment_path):
                            start, end = offset + word.start, offset + word.end
                            clamped = min(end, segment.end_seconds)
                            if (
                                word.surface
                                and math.isfinite(start)
                                and math.isfinite(end)
                                and segment.start_seconds <= start < clamped
                                and end <= end_limit
                            ):
                                words.append(Word(start, clamped, word.surface))
        except Exception as exc:
            raise ModelUnavailableError(
                f"ASR failed for lane {track.lane}: {exc}"
            ) from exc
        words.sort(key=lambda word: (word.start, word.end, word.surface))
        return words

    @staticmethod
    def _group_rows(
        timing_tracks: Sequence[TranscriptionTrack],
        preserved: Sequence[PreserveRow] | None,
    ) -> list[RowCandidate]:
        tracks = {track.lane: track for track in timing_tracks}
        midpoints_by_lane = {
            track.lane: [(token.startSeconds + token.endSeconds) / 2 for token in track.tokens]
            for track in timing_tracks
        }

        def words_between(lane: str, start: float, end: float) -> tuple[str, ...]:
            midpoints = midpoints_by_lane[lane]
            left, right = bisect_left(midpoints, start), bisect_left(midpoints, end)
            return tuple(token.text for token in tracks[lane].tokens[left:right])

        candidates: list[RowCandidate] = []
        if preserved is not None:
            for row in preserved:
                lane = row.speakerKey
                words = words_between(lane, row.startSeconds, row.endSeconds)
                fallback = None
                existing = _apply_backchannel_prior(row.text.strip())
                if MARKUP_RE.search(existing):
                    words = ()
                    fallback = existing
                elif not words:
                    fallback = existing
                    if not fallback:
                        raise DraftInputError(
                            f"preserved row {row.rowId} has no ASR words or existing text"
                        )
                sample_rate = tracks[lane].sampleRate
                start_sample = round(row.startSeconds * sample_rate)
                end_sample = max(start_sample + 1, round(row.endSeconds * sample_rate))
                candidates.append(
                    RowCandidate(
                        segment=Segment(row.rowId, lane, start_sample, end_sample, sample_rate),
                        words=words,
                        fallback_text=fallback,
                        preserved=row,
                    )
                )
            return candidates

        for track in timing_tracks:
            lane = track.lane
            if not track.tokens:
                continue
            segments = (
                Segment(segment.id, lane, segment.startSample, segment.endSample, segment.sampleRate)
                for segment in track.segments
            )
            lane_candidates = [
                RowCandidate(segment, words)
                for segment in segments
                if (words := words_between(lane, segment.start_seconds, segment.end_seconds))
            ]
            if not lane_candidates:
                raise DraftInputError(
                    f"S2 segmentation contained no ASR words for lane {lane}"
                )
            candidates.extend(lane_candidates)
        return candidates

    def _format_candidates(self, candidates: Sequence[RowCandidate]) -> dict[str, str]:
        formatted = {
            candidate.segment.id: candidate.fallback_text
            for candidate in candidates
            if candidate.fallback_text is not None
        }
        spoken = [candidate for candidate in candidates if candidate.words]
        if not spoken:
            return formatted
        formatter = self._get_formatter()
        lanes = sorted({candidate.segment.lane for candidate in spoken})
        for lane in lanes:
            lane_candidates = sorted(
                (candidate for candidate in spoken if candidate.segment.lane == lane),
                key=lambda candidate: (
                    candidate.segment.start_sample,
                    candidate.segment.end_sample,
                    candidate.segment.id,
                ),
            )
            try:
                texts = formatter.format_rows([candidate.words for candidate in lane_candidates])
            except Exception as exc:
                raise ModelUnavailableError(
                    f"punctuation inference failed for lane {lane}: {exc}"
                ) from exc
            if len(texts) != len(lane_candidates):
                raise ModelUnavailableError(
                    f"punctuation model returned the wrong row count for lane {lane}"
                )
            for candidate, text in zip(lane_candidates, texts):
                text = str(text).strip()
                if not text:
                    raise ModelUnavailableError(
                        f"punctuation model returned an empty row for lane {lane}"
                    )
                formatted[candidate.segment.id] = text
        return formatted

    def _prepare_audio(
        self,
        payload: DraftPayload,
        audio_paths: dict[str, Path],
    ) -> tuple[
        str,
        dict[str, AudioTrack],
        dict[str, Sequence[Segment]],
        dict[str, dict[str, float]],
    ]:
        """Prepare each lane in payload order; the returned dicts keep that order."""
        expected_lanes = [track.lane for track in payload.tracks]
        if set(audio_paths) != set(expected_lanes) or len(audio_paths) != len(expected_lanes):
            raise DraftInputError("audio paths must match exactly the payload lanes")
        preprocessing = (
            payload.options.preprocessing
            if payload.options is not None and payload.options.preprocessing is not None
            else self.settings.preprocessing
        )
        workspace = next(iter(audio_paths.values())).parent / "prepared"
        tracks: dict[str, AudioTrack] = {}
        coarse_by_lane: dict[str, Sequence[Segment]] = {}
        diagnostics: dict[str, dict[str, float]] = {}
        try:
            for lane in expected_lanes:
                track, pcm = prepare_track(
                    lane, audio_paths[lane], workspace, preprocessing
                )
                if preprocessing == "afftdn":
                    segmentation_pcm = pcm
                else:
                    pcm = None
                    _, segmentation_pcm = prepare_track(
                        lane, audio_paths[lane], workspace, "afftdn"
                    )
                coarse, lane_diagnostics = segment_track(
                    track, segmentation_pcm, self.settings.segmentation
                )
                tracks[lane] = track
                coarse_by_lane[lane] = coarse
                diagnostics[lane] = lane_diagnostics
                del pcm, segmentation_pcm
        except L0EngineError as exc:
            raise DraftInputError(str(exc)) from exc
        return preprocessing, tracks, coarse_by_lane, diagnostics

    def transcribe(
        self, payload: DraftPayload, audio_paths: dict[str, Path]
    ) -> TranscriptionResponse:
        started = time.perf_counter()
        preprocessing, tracks, coarse_by_lane, diagnostics = self._prepare_audio(
            payload, audio_paths
        )
        preprocess_finished = time.perf_counter()

        with self.model_session(), self._gpu_lock:
            inference_started = time.perf_counter()
            model = self._get_asr()
            words_by_lane = {
                lane: self._transcribe_lane(model, track, coarse_by_lane[lane])
                for lane, track in tracks.items()
            }
            asr_finished = time.perf_counter()
            del model

        def token_id(lane: str, track: AudioTrack, index: int, word: Word) -> str:
            identity = (
                payload.taskId, lane, track.pcm_sha256, str(index),
                word.start.hex(), word.end.hex(), word.surface,
            )
            return str(uuid.uuid5(TOKEN_NAMESPACE, "|".join(identity)))

        response_tracks = [
            TranscriptionTrack(
                lane=lane,
                tokens=[
                    TranscriptionToken(
                        id=token_id(lane, track, index, word),
                        text=word.surface,
                        startSeconds=word.start,
                        endSeconds=word.end,
                    )
                    for index, word in enumerate(words_by_lane[lane])
                ],
                segments=[
                    TimingSegment(
                        id=segment.id,
                        startSeconds=segment.start_seconds,
                        endSeconds=segment.end_seconds,
                        startSample=segment.start_sample,
                        endSample=segment.end_sample,
                        sampleRate=segment.sample_rate,
                    )
                    for segment in coarse_by_lane[lane]
                ],
                pcmSha256=track.pcm_sha256,
                sampleRate=track.sample_rate,
            )
            for lane, track in tracks.items()
        ]

        finished = time.perf_counter()
        return TranscriptionResponse(
            taskId=payload.taskId,
            tracks=response_tracks,
            summary={
                "taskId": payload.taskId,
                "trackCount": len(response_tracks),
                "tokenCount": sum(len(track.tokens) for track in response_tracks),
                "preprocessing": preprocessing,
                "latencyMs": {
                    "preparation": round((preprocess_finished - started) * 1000),
                    "gpuQueue": round((inference_started - preprocess_finished) * 1000),
                    "asr": round((asr_finished - inference_started) * 1000),
                    "total": round((finished - started) * 1000),
                },
                "segmentation": diagnostics,
            },
            models={"asr": self.model_summary()["asr"]},
        )

    def draft(self, timing: TranscriptionResponse, options: DraftOptions | None = None) -> DraftResponse:
        started = time.perf_counter()
        # The payload validates lane and preserved-row identities against the timing.
        try:
            task_id = DraftPayload(
                taskId=timing.taskId,
                tracks=[
                    {"lane": track.lane, "fieldName": f"audio:{index}"}
                    for index, track in enumerate(timing.tracks)
                ],
                options=options,
            ).taskId
        except ValidationError as exc:
            detail = "; ".join(error["msg"] for error in exc.errors(include_url=False))
            raise DraftInputError(f"draft options do not match the timing: {detail}") from exc
        preserved = options.preserveRows if options is not None else None
        with self.model_session(), self._gpu_lock:
            inference_started = time.perf_counter()
            candidates = self._group_rows(timing.tracks, preserved)
            formatted = self._format_candidates(candidates)
            inference_finished = time.perf_counter()

        track_hashes = {track.lane: track.pcmSha256 for track in timing.tracks}

        def row(candidate: RowCandidate) -> DraftRow:
            segment, kept = candidate.segment, candidate.preserved
            if kept is not None:
                return DraftRow(
                    id=kept.rowId, lane=segment.lane, startSeconds=kept.startSeconds,
                    endSeconds=kept.endSeconds, text=formatted[segment.id],
                )
            identity = (
                task_id, segment.lane, track_hashes[segment.lane],
                str(segment.start_sample), str(segment.end_sample),
            )
            return DraftRow(
                id=str(uuid.uuid5(ROW_NAMESPACE, "|".join(identity))),
                lane=segment.lane,
                startSeconds=round(segment.start_seconds, 6),
                endSeconds=round(segment.end_seconds, 6),
                text=formatted[segment.id],
            )

        if preserved is not None:
            candidates.sort(key=lambda candidate: candidate.preserved.index)
        else:
            lane_order = {track.lane: index for index, track in enumerate(timing.tracks)}
            candidates.sort(
                key=lambda candidate: (
                    candidate.segment.start_seconds,
                    lane_order[candidate.segment.lane],
                    candidate.segment.end_sample,
                ),
            )
        # DraftRow already rejects non-positive durations; only emptiness remains.
        rows = [row(candidate) for candidate in candidates]
        if not rows:
            raise DraftInputError("draft did not produce positive rows")
        finished = time.perf_counter()
        return DraftResponse(
            rows=rows,
            summary={
                "taskId": task_id,
                "trackCount": 2,
                "rowCount": len(rows),
                "wordCount": sum(len(candidate.words) for candidate in candidates),
                "preprocessing": timing.summary.get("preprocessing"),
                "preservedRows": preserved is not None,
                "latencyMs": {
                    "gpuQueue": round((inference_started - started) * 1000),
                    "l2": round((inference_finished - inference_started) * 1000),
                    "total": round((finished - started) * 1000),
                },
                "segmentation": timing.summary.get("segmentation", {}),
            },
            models=self.model_summary(),
        )
