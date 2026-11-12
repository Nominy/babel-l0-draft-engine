from __future__ import annotations

from collections.abc import Collection
import math
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


SAFE_NAME_RE = re.compile(r"^[\w.:-]+$", re.UNICODE)
# Speaker lanes a task may carry (Babel's native editor sorts 3+ participant recordings into lanes); their
# multipart fields are audio:1 … audio:N.
MAX_SPEAKER_LANES = 8
LANE_FIELD_RE = re.compile(r"^audio:[1-8]$")


class TrackSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    lane: str = Field(min_length=1, max_length=128)
    fieldName: str = Field(min_length=1, max_length=128)

    @field_validator("lane", mode="before")
    @classmethod
    def valid_lane(cls, value: object) -> object:
        if isinstance(value, str) and any(
            unicodedata.category(character) == "Cc" for character in value
        ):
            raise ValueError("must not contain control characters")
        return value

    @field_validator("fieldName")
    @classmethod
    def safe_field_name(cls, value: str) -> str:
        if not SAFE_NAME_RE.fullmatch(value):
            raise ValueError("must contain only letters, digits, underscore, dot, colon, or hyphen")
        return value


class PreserveRow(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rowId: str = Field(min_length=1, max_length=256)
    speakerKey: str = Field(min_length=1, max_length=128)
    startSeconds: float = Field(ge=0)
    endSeconds: float = Field(gt=0)
    text: str = Field(max_length=200_000)
    index: int = Field(ge=0)

    @field_validator("rowId", "speakerKey")
    @classmethod
    def clean_identity(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ord(character) < 32 for character in cleaned):
            raise ValueError("must be a non-empty identity without control characters")
        return cleaned

    @model_validator(mode="after")
    def positive_interval(self) -> "PreserveRow":
        if not math.isfinite(self.startSeconds) or not math.isfinite(self.endSeconds):
            raise ValueError("row timestamps must be finite")
        if self.endSeconds <= self.startSeconds:
            raise ValueError("preserved row duration must be positive")
        return self


class DraftOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preprocessing: Literal["raw", "afftdn"] | None = None
    preserveRows: list[PreserveRow] | None = Field(
        default=None, min_length=1, max_length=10_000
    )


class DraftPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    taskId: str = Field(min_length=1, max_length=256)
    tracks: list[TrackSpec] = Field(min_length=1, max_length=MAX_SPEAKER_LANES)
    options: DraftOptions | None = None

    @field_validator("taskId")
    @classmethod
    def valid_task_id(cls, value: str) -> str:
        if any(ord(character) < 32 for character in value):
            raise ValueError("must not contain control characters")
        return value

    @model_validator(mode="after")
    def unique_tracks(self) -> "DraftPayload":
        lanes = [track.lane for track in self.tracks]
        fields = [track.fieldName for track in self.tracks]
        if len(set(lanes)) != len(lanes):
            raise ValueError("track lanes must be unique")
        if len(set(fields)) != len(fields):
            raise ValueError("track fieldName values must be unique")
        preserved = self.options.preserveRows if self.options is not None else None
        if preserved is not None:
            row_ids = [row.rowId for row in preserved]
            indexes = [row.index for row in preserved]
            if len(set(row_ids)) != len(row_ids):
                raise ValueError("preserveRows rowId values must be unique")
            if len(set(indexes)) != len(indexes):
                raise ValueError("preserveRows index values must be unique")
            unknown_lanes = sorted({row.speakerKey for row in preserved} - set(lanes))
            if unknown_lanes:
                raise ValueError(
                    f"preserveRows reference unknown track lanes: {', '.join(unknown_lanes)}"
                )
        return self


class DraftRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    lane: str
    startSeconds: float
    endSeconds: float
    text: str

    @model_validator(mode="after")
    def positive_row(self) -> "DraftRow":
        if self.endSeconds <= self.startSeconds:
            raise ValueError("row duration must be positive")
        if not self.text.strip():
            raise ValueError("row text must not be empty")
        return self


class DraftResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rows: list[DraftRow] = Field(min_length=1)
    summary: dict[str, object]
    models: dict[str, object]

    def validate_rows(self, lanes: Collection[str]) -> None:
        """Reject untrusted rows outside ``lanes``, with non-finite or negative clocks, or reused IDs."""
        if any(row.lane not in lanes or not math.isfinite(row.startSeconds)
               or not math.isfinite(row.endSeconds) or row.startSeconds < 0
               for row in self.rows):
            raise ValueError("draft rows must have finite nonnegative timestamps and declared lanes")
        if len({row.id for row in self.rows}) != len(self.rows):
            raise ValueError("draft row IDs must be unique")


class TranscriptionToken(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str
    text: str = Field(min_length=1)
    startSeconds: float = Field(ge=0)
    endSeconds: float = Field(gt=0)

    @model_validator(mode="after")
    def positive_interval(self) -> "TranscriptionToken":
        if not math.isfinite(self.startSeconds) or not math.isfinite(self.endSeconds):
            raise ValueError("token timestamps must be finite")
        if self.endSeconds <= self.startSeconds:
            raise ValueError("token duration must be positive")
        return self


class TimingSegment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(min_length=1)
    startSeconds: float = Field(ge=0)
    endSeconds: float = Field(gt=0)
    startSample: int = Field(ge=0)
    endSample: int = Field(gt=0)
    sampleRate: int = Field(gt=0)

    @model_validator(mode="after")
    def positive_interval(self) -> "TimingSegment":
        if self.endSeconds <= self.startSeconds or self.endSample <= self.startSample:
            raise ValueError("segment duration must be positive")
        if not math.isclose(self.startSeconds, self.startSample / self.sampleRate, abs_tol=1e-5):
            raise ValueError("segment start sample and timestamp disagree")
        if not math.isclose(self.endSeconds, self.endSample / self.sampleRate, abs_tol=1e-5):
            raise ValueError("segment end sample and timestamp disagree")
        return self


class TranscriptionTrack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lane: str
    punctuationLabels: list[StrictInt] | None = None
    tokens: list[TranscriptionToken]
    segments: list[TimingSegment]
    pcmSha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sampleRate: int = Field(gt=0)


class TranscriptionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str
    accessToken: str | None = None
    tracks: list[TranscriptionTrack] = Field(min_length=1, max_length=MAX_SPEAKER_LANES)
    summary: dict[str, object]
    models: dict[str, object]


class DraftTimingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timing: TranscriptionResponse
    options: DraftOptions | None = None
