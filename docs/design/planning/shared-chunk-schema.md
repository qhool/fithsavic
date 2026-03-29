# Shared Chunk Schema Draft

## Purpose

This document proposes a common chunk definition shared by:

- [`FitherScoreV2`](../../../src/schemas/score.py)
- [`VocalMotorControl`](../../../src/schemas/vocal_motor.py)

The goal is to stop treating subtitle and metadata carry-through as score-only concerns. A chunk is the natural shared timed unit in both schemas, so common chunk fields should live in shared schema code and be reused by both score and vocal-motor models.

## Design Goals

- Preserve chunk identity across the full pipeline.
- Keep subtitle timing attached to the chunk that generated it.
- Preserve source metadata and provenance without sidecar files.
- Avoid duplicating shared timing and annotation structures across score and vocal motor.
- Keep the common base small and stable.

## Proposed Model Split

The cleanest split is:

1. shared chunk base in `src/schemas/common.py` or a new shared schema module
2. score-specific chunk payload in `src/schemas/score.py`
3. vocal-motor-specific chunk payload in `src/schemas/vocal_motor.py`

Conceptually:

```python
class ChunkMetadata(BaseModel):
    ...

class ChunkProvenance(BaseModel):
    ...

class CommonChunk(BaseModel):
    id: str
    speaker: str
    start: float
    duration: float
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    subtitles: list[SubtitleBlock] = Field(default_factory=list)
    provenance: ChunkProvenance | None = None

class ScoreChunk(CommonChunk):
    ...

class VocalMotorChunk(CommonChunk):
    ...
```

## Common Chunk Fields

## Required Core Fields

These already exist in both schemas and should become the common base:

- `id: str`
- `speaker: str`
- `start: float`
- `duration: float`

Interpretation:

- `id` is the stable chunk identifier within the document.
- `speaker` identifies which speaker owns the chunk.
- `start` is absolute start time on the full render timeline.
- `duration` is chunk-local duration.

## Shared Subtitle Field

Proposed field:

- `subtitles: list[SubtitleBlock] = Field(default_factory=list)`

Rationale:

- score already has subtitle blocks per chunk
- vocal motor should preserve those blocks without inventing a parallel subtitle structure
- subtitle timing is naturally chunk-local, matching the current score semantics

Recommendation:

- move `TokenSpan`, `ExplicitTokenizedLine`, `WordTokenizedLine`, `ExplicitSubtitleGroup`, `WordSubtitleGroup`, and `SubtitleBlock` out of `score.py` into shared schema code

## Shared Metadata Field

Proposed field:

- `metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)`

Recommended shape:

```python
class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)
    attrs: dict[str, JsonValue] = Field(default_factory=dict)
```

Where `JsonValue` is a shared JSON-like recursive type alias or a small serializable-value union.

Interpretation:

- `tags` provides lightweight typed labels for routing, search, and debugging
- `attrs` provides structured extensibility for chunk-scoped metadata that is not yet stable enough for dedicated top-level fields

Examples:

- mood cluster
- discourse function
- phrase type
- rendering hints
- translator notes
- chunk classification such as `["generated_from_score"]`

Why not only `dict[str, Any]`:

- because this will become part of the serialized interchange contract
- keeping it JSON-like avoids accidental Python-only values

## Shared Provenance Field

Proposed field:

- `provenance: ChunkProvenance | None = None`

Recommended shape:

```python
class ChunkProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_chunk_id: str | None = None
    source_document: str | None = None
    stage: str | None = None
```

Interpretation:

- `source_chunk_id` ties a derived chunk back to its origin
- `source_document` can name or path the upstream artifact if needed
- `stage` indicates which pipeline stage emitted the chunk

This should stay narrow in the schema. Richer provenance can still live in `metadata.attrs`.

## Fields That Should Stay Score-Specific

These should remain only on score chunks:

- `upper_notes`
- `lower_notes`
- `clacks`
- `expression`

Reason:

- they are symbolic musical or acoustic score events, not articulatory controls

## Fields That Should Stay Vocal-Motor-Specific

These should remain only on vocal-motor chunks:

- `channels`

Reason:

- articulatory control channels are specific to the motor-control stage

## Proposed Refactor Path

## Step 1

Move subtitle model types from `score.py` into shared schema code.

## Step 2

Create:

- `ChunkMetadata`
- `ChunkProvenance`
- `CommonChunk`

## Step 3

Refactor score chunk:

```python
class Chunk(CommonChunk):
    upper_notes: list[NoteEvent]
    lower_notes: list[NoteEvent]
    clacks: list[ClackEvent] = Field(default_factory=list)
    expression: list[ExpressionCurve] = Field(default_factory=list)
```

## Step 4

Refactor vocal-motor chunk:

```python
class VocalMotorChunk(CommonChunk):
    channels: Channels
```

## Proposed Validation Rules

Shared validation on `CommonChunk`:

- `start >= 0`
- `duration > 0`
- subtitle blocks must lie within chunk-local duration
- subtitle line time indices must lie within their subtitle block

Score-specific validation remains:

- note ordering
- clack ordering
- expression signal span checks

Vocal-motor-specific validation remains:

- channel signal span checks
- jaw-clack ordering

## Open Design Choices

## Metadata Strictness

Open question:

- should `metadata.attrs` be an open JSON map
- or should common metadata be fully typed from the start

Recommendation:

- start with `tags + attrs`
- promote heavily used keys into typed fields later

## Provenance Depth

Open question:

- should provenance only record the immediate upstream chunk
- or track a full lineage

Recommendation:

- record only immediate upstream linkage in the schema
- keep full lineage external or in metadata if needed

## Subtitle Ownership

Open question:

- should vocal motor always carry subtitles
- or only when translated from score

Recommendation:

- make subtitles optional by default
- preserve them whenever the source score had them

## Recommended Near-Term Shape

If we want the smallest useful first pass, the common chunk definition should be:

```python
class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tags: list[str] = Field(default_factory=list)
    attrs: dict[str, JsonValue] = Field(default_factory=dict)


class ChunkProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_chunk_id: str | None = None
    source_document: str | None = None
    stage: str | None = None


class CommonChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    speaker: str
    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)
    subtitles: list[SubtitleBlock] = Field(default_factory=list)
    provenance: ChunkProvenance | None = None
```

This is enough to solve the current Phase 0 requirement without overcommitting the long-term provenance model.
