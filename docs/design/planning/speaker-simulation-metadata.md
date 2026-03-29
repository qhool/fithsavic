# Speaker Simulation Metadata Draft

## Purpose

This document proposes the next expansion of the shared [`Speaker`](../../../src/schemas/speaker.py) schema so it can carry the non-time-varying simulation parameters needed by the new vocal-motor and acoustic-rendering pipeline.

This draft follows the Phase 0 decisions already made:

- add pitch-to-tension mapping
- add pitch-to-adduction/abduction mapping
- add clack profile
- defer speaker-level variability metadata to a later pass

## Design Goals

- keep speaker files usable as standalone simulation parameter files
- keep inline score speaker metadata schema-identical to standalone speaker files
- separate static speaker parameters from time-varying vocal-motor signals
- avoid hard-coding simulator internals too early while still making the schema useful

## Proposed Additions

The smallest useful first pass is to add three new structured fields:

- `pitch_mapping`
- `source_control_mapping`
- `clack_profile`

Recommended shape:

```python
class Speaker(BaseModel):
    ...
    pitch_mapping: PitchMapping | None = None
    source_control_mapping: SourceControlMapping | None = None
    clack_profile: ClackProfile | None = None
```

## 1. Pitch Mapping

This field answers:

- how a target pitch relates to syringeal tension

Proposed model:

```python
class AffineMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset: float = 0.0
    scale: float = 1.0
    clamp_min: float | None = None
    clamp_max: float | None = None


class PitchMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["midi", "hz", "relative_degree"] = "midi"
    left_tension: AffineMapping | None = None
    right_tension: AffineMapping | None = None
    shared_tension: AffineMapping | None = None
```

Interpretation:

- `basis` says what pitch domain the mapping expects
- `left_tension` and `right_tension` allow source asymmetry
- `shared_tension` is a convenient symmetric default

Why start affine:

- simple to implement
- easy to reason about
- does not prevent a richer mapping later

Future extension path:

- piecewise mapping
- polynomial mapping
- symbolic mapping via `Signal` or expression-like schema

## 2. Source Control Mapping

This field answers:

- how pitch or general source state influences adduction and abduction defaults

Proposed model:

```python
class SourceSideMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    medial_adduction: AffineMapping | None = None
    lateral_abduction: AffineMapping | None = None


class SourceControlMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["midi", "hz", "relative_degree", "tension"] = "tension"
    left: SourceSideMapping | None = None
    right: SourceSideMapping | None = None
    shared: SourceSideMapping | None = None
```

Interpretation:

- defines static speaker-specific defaults or transfer functions for source closure behavior
- can be applied by the score-to-vocal-motor translator when notes are converted into control trajectories

Why separate this from `pitch_mapping`:

- tension, adduction, and abduction are related but not identical
- this avoids assuming one direct mapping is enough for all source-state dimensions

## 3. Clack Profile

This field answers:

- how a speaker’s jaw clacks behave mechanically and acoustically

Proposed model:

```python
class ClackClosureProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed_scale: float = 1.0
    hardness_scale: float = 1.0
    damping_scale: float = 1.0
    contact_width_ms: float | None = Field(default=None, ge=0)


class ClackProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    soft: ClackClosureProfile | None = None
    hard: ClackClosureProfile | None = None
    close: ClackClosureProfile | None = None
```

Interpretation:

- `speed_scale` affects how quickly the closure happens
- `hardness_scale` affects impact sharpness or stiffness
- `damping_scale` affects decay and resonance suppression
- `contact_width_ms` gives a nominal contact duration hint

Why separate by clack type:

- score already distinguishes clack categories
- speakers may realize those categories differently

## Relationship To Existing Fields

These additions do not replace the current fields:

- `characteristic_tune`
- `whistle_timbre`
- `clack_timbre`
- `base_register_midi`

Proposed interpretation after expansion:

- `characteristic_tune`
  - prosodic identity and score-generation behavior
- `base_register_midi`
  - pitch reference for symbolic score realization
- `whistle_timbre`
  - acoustic/timbre hints
- `clack_timbre`
  - timbral/instrumental clack hints
- `pitch_mapping`
  - static pitch-to-tension transfer behavior
- `source_control_mapping`
  - static adduction/abduction transfer behavior
- `clack_profile`
  - static clack mechanics

## Proposed First-Pass Schema

If we want the smallest concrete next step, this is the recommended first-pass addition:

```python
class AffineMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset: float = 0.0
    scale: float = 1.0
    clamp_min: float | None = None
    clamp_max: float | None = None


class PitchMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["midi", "hz", "relative_degree"] = "midi"
    shared_tension: AffineMapping | None = None
    left_tension: AffineMapping | None = None
    right_tension: AffineMapping | None = None


class SourceSideMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    medial_adduction: AffineMapping | None = None
    lateral_abduction: AffineMapping | None = None


class SourceControlMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    basis: Literal["midi", "hz", "relative_degree", "tension"] = "tension"
    shared: SourceSideMapping | None = None
    left: SourceSideMapping | None = None
    right: SourceSideMapping | None = None


class ClackClosureProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed_scale: float = 1.0
    hardness_scale: float = 1.0
    damping_scale: float = 1.0
    contact_width_ms: float | None = Field(default=None, ge=0)


class ClackProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    soft: ClackClosureProfile | None = None
    hard: ClackClosureProfile | None = None
    close: ClackClosureProfile | None = None
```

And then:

```python
class Speaker(BaseModel):
    ...
    pitch_mapping: PitchMapping | None = None
    source_control_mapping: SourceControlMapping | None = None
    clack_profile: ClackProfile | None = None
```

## Why Not Put This In `ExpressionContext`

These are speaker-static parameters, not shared symbolic program state.

They belong on `Speaker` because:

- they travel naturally with the speaker definition
- standalone speaker files should be self-sufficient
- inline score or vocal-motor speaker blocks should preserve the same information

## Why Not Add Variability Now

You already chose to defer speaker-level variability metadata.

That is the right call for this pass because:

- variability semantics are likely to depend on the simulation model
- the approved `fvmath` function library is not yet fixed
- the compilation strategy for stochastic functions should be nailed down before speaker-side variability schema is frozen

## Open Questions

## Mapping Domain

Open question:

- should pitch mappings be based on `midi`, `hz`, or score-relative pitch directly

Recommendation:

- start with `midi` because the current speaker schema already uses `base_register_midi`
- keep the `basis` field so future renderers can switch domains cleanly

## Affine Versus Richer Mappings

Open question:

- are affine mappings enough for the first translator

Recommendation:

- yes for the first pass
- add piecewise or symbolic mappings only after the translation behavior is exercised on real examples

## Asymmetry

Open question:

- should left/right asymmetry be required or optional

Recommendation:

- optional
- use `shared_*` first, then override per side only when needed

## Clack Profile Depth

Open question:

- do we need more clack parameters immediately

Recommendation:

- no
- start with speed, hardness, damping, and optional contact width

## Recommended Next Step

After this draft, the next concrete move is to turn the proposed classes into actual schema additions in [`speaker.py`](../../../src/schemas/speaker.py), then add one or two speaker fixtures that exercise:

- a symmetric speaker
- an asymmetric speaker
- distinct soft and hard clack behavior
