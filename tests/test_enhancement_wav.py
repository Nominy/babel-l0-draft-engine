from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import pytest

from l0_draft_engine import enhancement
from l0_draft_engine.enhancement import COPY_BYTES, _finite_float32, _validate_wav


FLOAT32_MAX = struct.unpack("<f", b"\xff\xff\x7f\x7f")[0]


def float_wav(path, samples: list[float], rate: int = 16000):
    data = struct.pack(f"<{len(samples)}f", *samples)
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt "
                     + struct.pack("<IHHIIHH", 16, 3, 1, rate, rate * 4, 4, 32)
                     + b"data" + struct.pack("<I", len(data)) + data)
    return path, SimpleNamespace(sampleRate=rate, frameCount=len(samples))


# Two full copy blocks plus a tail, so a bad sample late in the stream is reached.
FRAMES = COPY_BYTES // 2 + 3


@pytest.mark.parametrize("name, samples", [
    ("normal", [math.sin(index / 7) * 0.5 for index in range(FRAMES)]),
    ("huge-finite", [FLOAT32_MAX, FLOAT32_MAX, -FLOAT32_MAX] * (FRAMES // 3)),
])
def test_float_wav_with_finite_samples_is_accepted(tmp_path, name, samples):
    _validate_wav(*float_wav(tmp_path / f"{name}.wav", samples), output=False)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("position", [0, FRAMES - 1])
def test_float_wav_with_nonfinite_sample_is_rejected(tmp_path, bad, position):
    samples = [0.25] * FRAMES
    samples[position] = bad
    path, identity = float_wav(tmp_path / "bad.wav", samples)
    with pytest.raises(ValueError, match="^source WAV contains invalid float samples$"):
        _validate_wav(path, identity, output=False)


def test_opposite_infinities_are_rejected_even_though_they_cancel():
    assert not _finite_float32(struct.pack("<2f", math.inf, -math.inf))


def test_nonfinite_fast_sum_falls_back_to_the_exact_sample_scan(monkeypatch):
    # Should the fast sum ever overflow on finite samples, the exact scan decides.
    monkeypatch.setattr(enhancement, "sum", lambda values: math.inf, raising=False)
    assert _finite_float32(struct.pack("<3f", FLOAT32_MAX, FLOAT32_MAX, 1.0))
    assert not _finite_float32(struct.pack("<3f", FLOAT32_MAX, math.nan, 1.0))


def test_truncated_float_block_keeps_the_struct_error():
    with pytest.raises(struct.error):
        _finite_float32(b"\x00\x00\x80")
