# Vocal Motor Field Interpretation

## Status

This is a Phase 0 working interpretation of the current [`VocalMotorControl`](../../../src/schemas/vocal_motor.py) schema.

It is not yet a formal specification. It records:

- the best current interpretation of every field in the existing schema
- the intended runtime semantics for symbolic controls
- the most obvious gaps between the current schema and the desired renderer contract

## Confirmed Phase 0 Decisions

The following assumptions are now explicitly chosen:

1. Signal expressions use chunk-local time `t`.
2. Symbolic vocal motor should be stored as such, not flattened eagerly.
3. Random variability should be expressed through approved `fvmath` library functions.
4. The speaker schema should be expanded in the near term to hold:
   - pitch-to-tension mapping
   - pitch-to-adduction/abduction mapping
   - clack profile
5. Speaker-level variability metadata is deferred to a later pass.
6. Subtitles and metadata should move into a common chunk definition shared by score and vocal motor.
7. Compilation should produce a shared library, likely a `.so`, exposing functions that return numeric values given `t`.
8. Final ABI details are deferred until the simulation system is chosen.

## High-Level Interpretation

`VocalMotorControl` is best interpreted as a chunked articulatory control plan for acoustic rendering.

Each chunk:
- belongs to one speaker
- occupies an absolute time interval in the full utterance timeline
- contains chunk-local symbolic control signals for respiratory, syringeal, tract, tongue, and jaw behavior

Under this interpretation:

- `chunk.start` is absolute time in the whole render
- signal expressions use chunk-local time `t`, with `t = 0` at chunk onset
- signals may remain symbolic through authoring, serialization, and score-to-vocal-motor translation
- a later compilation step expands symbols and lowers them into executable control functions for the simulator
- the compiled result is expected to be a shared library dynamically loaded by the simulator

## Intended Symbolic Semantics

The schema should be treated as allowing the full symbolic system already defined in [`common.py`](../../../src/schemas/common.py):

- scalar numeric signals
- scalar symbolic expressions
- piecewise signals
- symbolic reuse through `ExpressionContext.signals`
- symbolic constants, variables, and functions

Best current interpretation:

- translator output is allowed to stay symbolic
- compilation is a separate stage from translation
- compilation expands symbolic references and may lower them via SymPy facilities, potentially including generated C or C++
- approved variability functions are part of the symbolic language contract even if their implementation library is added later

## Top-Level Object

## `format`

Current field:
- string, fixed to `fither-vocal-motor-control-v1`

Interpretation:
- version tag for the serialized vocal-motor interchange format
- should change only when wire semantics change, not just implementation details

## `meta`

Current type:
- [`Meta`](../../../src/schemas/vocal_motor.py)

Interpretation:
- global interpretation contract for time and control-value semantics
- should tell the compiler and simulator how to interpret all signals unless overridden by a future extension

## `expression_context`

Current type:
- [`ExpressionContext`](../../../src/schemas/common.py)

Interpretation:
- the symbolic namespace for all vocal-motor signals
- contains reusable definitions shared across chunks and channels
- should be preserved into the compilation stage rather than flattened immediately unless there is a strong reason to canonicalize earlier
- should also be the namespace from which approved `fvmath` variability functions are resolved during compilation

## `speakers`

Current type:
- shared speaker definitions or external speaker file reference from [`speaker.py`](../../../src/schemas/speaker.py)

Interpretation:
- speaker identity plus non-time-varying simulation parameters
- may be inline or externally referenced

Phase 0 assumption:
- this should become the home for nearly all non-time-varying acoustic simulation parameters

That likely includes:
- anatomy defaults
- tract defaults
- pitch-to-tension mappings
- pitch-to-airflow or pitch-to-adduction mappings
- clack speed, hardness, and damping characteristics
- timbre defaults

Schema gap:
- the current `Speaker` schema does not yet encode the newly agreed near-term additions:
  - pitch-to-tension mapping
  - pitch-to-adduction/abduction mapping
  - clack profile

Deferred:
- speaker-level variability profiles such as quaver, jitter, shimmer, or turbulence tendencies

## `chunks`

Current type:
- list of [`VocalMotorChunk`](../../../src/schemas/vocal_motor.py)

Interpretation:
- the primary timed control units
- each chunk is a speaker-local articulatory control plan over an interval
- different speakers may overlap in absolute time
- chunks for the same speaker may not overlap
- this schema should eventually share a common chunk base with score so subtitles and metadata survive translation in a structured way

Best current interpretation:
- chunk-local control signals should be continuous in local time, but global continuity across adjacent chunks is a translation and compilation policy question

## Meta Fields

## `meta.time_unit`

Current value:
- `"s"`

Interpretation:
- all chunk timing, clack timing, and signal segment boundaries are measured in seconds

## `meta.value_domain`

Current value:
- `"normalized"`

Interpretation:
- motor control values are dimensionless normalized control intents rather than direct physical units
- the simulator should map these normalized values into physical or acoustic parameters using speaker metadata and model-specific calibration

## `meta.value_range`

Current value:
- `(0.0, 1.0)`

Interpretation:
- the intended canonical control range for most motor channels
- values near `0` should be interpreted as low activation / open / relaxed / absent depending on the channel
- values near `1` should be interpreted as high activation / closed / constricted / present depending on the channel

Important caveat:
- this is a normalization contract, not a guarantee that every physical quantity scales linearly with control value

## Symbolic Context Fields

## `expression_context.expression_language`

Current value:
- `"fvmath-1"`

Interpretation:
- names the symbolic expression language accepted by vocal-motor signals
- should stay valid through translation, storage, and compilation

## `expression_context.constants`

Interpretation:
- stable symbolic constants reused across vocal-motor expressions
- good for speaker-independent or document-local scalar values

Examples:
- default tension baseline
- tract neutral values
- clack closure constants

## `expression_context.variables`

Interpretation:
- scalar runtime parameters available to symbolic expressions
- best interpreted as configurable render inputs or reusable control coefficients

Examples:
- vibrato rate
- speaking effort coefficient
- environment-dependent airflow scaling

## `expression_context.functions`

Interpretation:
- named symbolic helper functions used to keep signals readable and reusable
- should survive into compilation rather than being forced inline too early

Examples:
- oscillators
- envelope functions
- response curves
- mapping functions from pitch target to motor activation
- approved variability functions such as future quaver or noise helpers

## `expression_context.signals`

Interpretation:
- named time-varying symbolic signals reusable across channels or chunks
- appropriate for control motifs, modulation sources, or shared envelopes

Examples:
- jaw wobble
- common respiratory pulse
- quaver driver
- noise modulation source

Important Phase 0 interpretation:
- these are a first-class part of vocal motor authoring, not just an implementation shortcut

## Chunk Fields

## `chunk.id`

Interpretation:
- stable identifier for the chunk within the vocal-motor document
- should support diagnostics, traceability back to score chunks, and cache keys

Best practice interpretation:
- if derived from score, keep a traceable relationship to the source score chunk ID

## `chunk.speaker`

Interpretation:
- speaker ID whose static metadata governs interpretation of the control channels

## `chunk.start`

Interpretation:
- absolute chunk onset time in the full render timeline

## `chunk.duration`

Interpretation:
- chunk-local control horizon in seconds
- all local signals and clack events are interpreted relative to this duration

## `chunk.channels`

Interpretation:
- the actual articulatory control bundle for this chunk

## Respiration Fields

## `respiration.air_sac_pressure_drive`

Interpretation:
- normalized target drive for the sub-syringeal pressure reservoir
- should influence available acoustic energy and sustain
- likely the primary slow energy-supply control

Best current interpretation:
- higher values mean stronger available pressure for whistle generation and possibly stronger clack energy coupling

## `respiration.expiratory_drive`

Interpretation:
- normalized expiratory activation pushing air out through the sound-producing tract
- likely interacts with `air_sac_pressure_drive` rather than replacing it

Best current interpretation:
- controls active outward airflow demand

## `respiration.inspiratory_brake`

Interpretation:
- normalized braking or opposition to expiratory flow
- useful for fine pressure control, tapering, and constraining airflow without fully dropping reservoir pressure

Best current interpretation:
- larger values reduce or resist outflow, possibly shaping phrase endings and dynamic control

## Syrinx Fields

## `syrinx_left.labial_tension`

Interpretation:
- normalized tension control for the left sound source
- most likely the main determinant of left-source target pitch after mapping through speaker metadata

Phase 0 assumption:
- speaker metadata should contain a pitch-to-tension mapping or inverse mapping needed to interpret this field

## `syrinx_left.medial_adduction`

Interpretation:
- normalized medial closure or approach of the left labial structures
- likely controls voicing efficiency, onset stability, tonal purity, and source intensity

## `syrinx_left.lateral_abduction`

Interpretation:
- normalized opening or withdrawal of the left labial structures
- likely increases leakage, breathiness, turbulence, or source suppression depending on other controls

Best current interpretation:
- `medial_adduction` and `lateral_abduction` should not be treated as exact inverses; both may contribute to a more complex source-state model

## `syrinx_right.labial_tension`

Interpretation:
- same as left side, for the right sound source

## `syrinx_right.medial_adduction`

Interpretation:
- same as left side, for the right sound source

## `syrinx_right.lateral_abduction`

Interpretation:
- same as left side, for the right sound source

## Upper Tract Field

## `upper_tract.laryngeal_aperture`

Interpretation:
- normalized aperture or coupling in the upper tract immediately above the sound source region
- likely affects brightness, leakage, filtering, and possibly noisy versus tonal balance

Best current interpretation:
- this is a coarse tract gate or coupling control, not yet a full tract shape model

## Tongue Fields

These fields are best interpreted as a low-dimensional articulatory shape basis rather than independent anatomical absolutes.

## `tongue.protraction`

Interpretation:
- forward displacement tendency of the tongue body

## `tongue.retraction`

Interpretation:
- backward displacement tendency of the tongue body

## `tongue.elevation`

Interpretation:
- raising tendency of the tongue mass

## `tongue.depression`

Interpretation:
- lowering tendency of the tongue mass

## `tongue.arching`

Interpretation:
- curvature or doming tendency of the tongue shape

## `tongue.tip_constriction`

Interpretation:
- apical narrowing or tip-based constriction

Best current interpretation of the tongue bundle:
- these fields collectively shape resonant coloration and aerodynamic constriction
- they should not be assumed to form a perfectly orthogonal control space
- the simulator should be free to map them into a lower-level tract model through speaker-specific anatomy metadata

## Jaw Fields

## `jaw.position`

Interpretation:
- normalized jaw opening / closing trajectory over chunk-local time
- likely affects tract resonance, clack readiness, and the geometry of collision events

Best current interpretation:
- this is the slow jaw posture channel, separate from the discrete clack events

## `jaw.clacks`

Interpretation:
- discrete jaw-contact events layered on top of jaw posture
- each event contributes a transient acoustic impact and possibly a brief articulatory closure

## Clack Event Fields

## `clack.t`

Interpretation:
- chunk-local event time in seconds

## `clack.closure_drive`

Interpretation:
- normalized intensity or decisiveness of the clack closure
- likely controls one or more of:
  - transient amplitude
  - collision stiffness
  - closure speed
  - spectral sharpness

Phase 0 assumption:
- speaker metadata should provide the static mapping from `closure_drive` to concrete clack mechanics

## Timing Semantics

Best current interpretation:

- chunks live on an absolute render timeline
- all signals inside a chunk use chunk-local time
- signal segment starts are local to the chunk
- clack times are local to the chunk
- translation and compilation are responsible for reconciling local-time signals with absolute-time rendering

## Speaker Interpretation

The `speaker` object should be interpreted as the static parameter block for simulation.

That means it should eventually include nearly all non-time-varying parameters such as:

- baseline anatomy
- tract scale and resonator defaults
- source asymmetry defaults
- pitch-to-tension mapping
- pitch-to-adduction/abduction mapping
- airflow calibration
- clack mechanical properties

Best current interpretation:
- near-term speaker expansion should focus on pitch mapping and clack profile data
- variability definitions are deferred at the speaker-schema level for now
- when variability is introduced later, it should likely feed symbolic `fvmath` modulation functions compiled into deterministic render-time behavior

Schema gap:
- the current `Speaker` schema only contains a small subset of this

## Metadata And Subtitle Carry-Through

Desired Phase 0 interpretation:

- vocal motor should preserve relevant score metadata and subtitle/provenance content
- this should happen through a shared common chunk definition rather than sidecar files or implicit traceability

Most likely needs:
- top-level provenance or source metadata
- chunk-level subtitle carry-through aligned with score chunks
- common chunk fields reused by both score and vocal-motor schemas

Schema gap:
- the current vocal-motor schema does not yet contain subtitle or provenance fields

## Compilation Interpretation

Best current interpretation of the future compiler:

- input: symbolic `VocalMotorControl`
- output: a compiled shared library, likely a `.so`, exposing executable control functions for simulation

Responsibilities:
- expand symbolic definitions
- perform sub-segmentation where symbolic dependencies require it
- bind approved variability functions from the symbolic library
- generate deterministic compiled functions for each channel

Possible backend path:
- SymPy expression lowering
- C or C++ code generation
- shared-library build output
- simulator-side `dlopen`

Intended function shape:
- exported functions should return a numeric value given `t`
- the ABI still needs to define how speaker, chunk, and channel selection are encoded

## Current Schema Gaps

The current schema is usable as a minimal vocal-motor interchange format, but it likely needs extension for the intended renderer. The most obvious gaps are:

1. No structured subtitle carry-through.
2. No structured score provenance or metadata carry-through.
3. No shared common chunk definition with score.
4. No explicit acoustic-simulation parameter block in `Speaker`.
5. No explicit pitch-to-tension mapping representation.
6. No explicit pitch-to-adduction/abduction mapping representation.
7. No explicit clack mechanical profile representation.
8. No explicit compiled-control artifact contract.
9. No defined `fvmath` variability-function library yet.

## Recommended Phase 0 Decisions

1. Draft the common chunk definition shared between score and vocal motor.
2. Propose the first speaker-schema additions for pitch mapping and clack profile.
3. Define the first approved `fvmath` variability-function library.
4. Defer the final `.so` ABI definition until the simulation system is chosen.
