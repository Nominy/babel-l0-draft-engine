from __future__ import annotations

from array import array
import math
import wave

import pytest

from l0_draft_engine.pipeline import (
    AudioTrack,
    SegmentationConfig,
    _frame_dbfs,
    prepare_track,
    segment_track,
)


SAMPLE_RATE = 1_000
CONFIG = SegmentationConfig(
    frame_ms=10,
    threshold_margin_db=8.0,
    threshold_min_dbfs=-60.0,
    threshold_max_dbfs=-36.0,
    bridge_gap_ms=10,
    minimum_activity_ms=20,
    coarse_silence_ms=1_000,
)


def pcm(*runs: tuple[int, int]) -> bytes:
    samples = array("h")
    for duration_ms, amplitude in runs:
        samples.extend([amplitude] * duration_ms)
    return samples.tobytes()


def track_for(audio: bytes) -> AudioTrack:
    return AudioTrack(
        lane="speaker-1",
        source_path="source.wav",
        derived_path="denoised.wav",
        sample_rate=SAMPLE_RATE,
        frame_count=len(audio) // 2,
        source_sha256="source",
        pcm_sha256="denoised",
    )


def s2_ranges(audio: bytes) -> list[tuple[int, int]]:
    coarse, _ = segment_track(track_for(audio), audio, CONFIG)
    return [(segment.start_sample, segment.end_sample) for segment in coarse]


def test_s2_keeps_silence_shorter_than_one_second_inside_segment() -> None:
    audio = pcm((200, 0), (300, 2_000), (990, 0), (300, 2_000), (200, 0))

    assert s2_ranges(audio) == [(200, 1_790)]


def test_s2_splits_on_exactly_one_second_of_silence() -> None:
    audio = pcm((200, 0), (300, 2_000), (1_000, 0), (300, 2_000), (200, 0))

    assert s2_ranges(audio) == [(200, 500), (1_500, 1_800)]


def test_s2_ignores_short_noise_impulses_on_denoised_lane() -> None:
    audio = pcm((200, 0), (10, 2_000), (200, 0))

    coarse, diagnostics = segment_track(track_for(audio), audio, CONFIG)

    assert coarse == []
    assert diagnostics["active_fraction"] == 0.0


def test_frame_dbfs_matches_truncated_integer_rms_including_partial_frame() -> None:
    samples = array("h", [-32768, 32767, 0, 1, -1, 2, 3, 12_345, -23_456, 7, 5, -5, 32767])

    def reference(frame: array) -> float:
        rms = int(math.sqrt(sum(sample * sample for sample in frame) / len(frame)))
        return 20.0 * math.log10(max(rms, 1) / 32768.0)

    values, frame_samples = _frame_dbfs(samples.tobytes(), SAMPLE_RATE, 4)

    assert frame_samples == 4
    assert len(values) == 4
    assert values == [reference(samples[start : start + 4]) for start in range(0, len(samples), 4)]
    assert _frame_dbfs(array("h", [0] * 10).tobytes(), SAMPLE_RATE, 10) == ([20.0 * math.log10(1 / 32768.0)], 10)


@pytest.mark.parametrize("mode", ["raw", "afftdn"])
def test_preprocessing_preserves_exact_resampled_frame_count(tmp_path, mode: str) -> None:
    source_rate = 48_000
    source_frame_count = round(2.035 * source_rate)
    samples = array(
        "h",
        (
            round(4_000 * math.sin(2 * math.pi * 220 * index / source_rate))
            for index in range(source_frame_count)
        ),
    )
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(source_rate)
        audio.writeframes(samples.tobytes())

    track, processed = prepare_track("speaker-1", source, tmp_path / "prepared", mode)

    expected_frames = round(source_frame_count * 16_000 / source_rate)
    assert track.frame_count == expected_frames
    assert len(processed) == expected_frames * 2
