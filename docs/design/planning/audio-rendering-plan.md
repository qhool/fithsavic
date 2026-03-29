# Audio Rendering Plan

## Purpose

This document lays out a multi-phase plan for replacing the current MIDI-oriented renderer with a new audio pipeline built around:

1. `fither-score-v2` -> `fither-vocal-motor-control-v1`
2. `fither-vocal-motor-control-v1` -> compiled executable controls
3. compiled executable controls -> acoustic simulation -> audio output

The main goal is to move from a symbolic score renderer to a physiology-aware rendering stack without forcing both problems to be solved at once.

## Current State

- The score pipeline now produces [`FitherScoreV2`](../../../src/schemas/score.py).
- A separate [`VocalMotorControl`](../../../src/schemas/vocal_motor.py) schema exists, but there is no translator from score to vocal motor yet.
- The current [`renderer.py`](../../../src/speech/renderer.py) is still effectively a score-to-MIDI renderer with a simple fallback WAV synthesizer.
- Shared speaker metadata lives in [`speaker.py`](../../../src/schemas/speaker.py), including optional `characteristic_tune`.
- Shared expression and signal machinery lives in [`common.py`](../../../src/schemas/common.py), with SymPy-backed `Signal` realization.
- The current vocal-motor schema is intentionally small and does not yet encode every non-time-varying acoustic parameter, subtitle carry-through, or provenance field that the new renderer will likely need.

## Phase 0 Decisions

The following Phase 0 decisions are now fixed unless revised explicitly later:

- Vocal-motor signal expressions use chunk-local time `t`.
- Symbolic vocal motor is a supported stored interchange format, not just an internal intermediate.
- Random variability should be expressed as `fvmath` functions, with a library of approved functions defined separately.
- Shared speaker metadata should be expanded to include pitch-to-tension mapping, pitch-to-adduction/abduction mapping, and clack profile data.
- Variability metadata on speakers is deferred to a later pass.
- Subtitles and metadata should move into a common chunk definition shared by score and vocal motor.
- The compilation step should target a shared library artifact, likely a `.so`, that the simulator can `dlopen`.
- The compiled library interface should expose functions that return numeric values from time `t`.
- Final ABI details are deferred until the simulation system is nailed down.

## Target Architecture

The new renderer should be split into four clear layers.

### 1. Score Realization Layer

Input:
- `FitherScoreV2`

Output:
- a time-resolved vocal-motor control object conforming to `VocalMotorControl`

Responsibilities:
- turn symbolic note/clack/expression events into continuous or piecewise motor-control signals
- resolve score-time pitch, loudness, noise, and articulation information into tract and syrinx control trajectories
- preserve speaker identity and speaker metadata
- carry score subtitles and relevant metadata/provenance into vocal motor output
- allow vocal-motor output to remain symbolic rather than forcing eager expansion at translation time

### 2. Control Compilation Layer

Input:
- symbolic `VocalMotorControl`

Output:
- a compiled executable control bundle for the simulator

Responsibilities:
- expand symbolic definitions from `ExpressionContext`
- realize named functions, constants, signals, and reused subexpressions into executable control functions
- optionally lower symbolic expressions via SymPy code generation, including possible C or C++ code generation
- resolve stochastic or variability definitions expressed through approved `fvmath` functions into executable implementations
- provide a stable contract for simulator-time evaluation without requiring the simulator itself to understand the full symbolic layer
- emit a compiled shared-library target, likely a `.so`, suitable for dynamic loading by the simulator
- define the exported function ABI for chunk/channel evaluation at time `t`

### 3. Acoustic Simulation Layer

Input:
- compiled executable controls

Output:
- one or more audio buffers plus optional analysis products

Responsibilities:
- simulate whistle generation, dual-tone interactions, tract filtering, noise, and clack transients
- handle chunked control input with stable timing and speaker separation
- expose intermediate observability so motor controls can be inspected against resulting acoustics

### 4. Packaging Layer

Input:
- rendered audio plus metadata

Output:
- WAV/MP3 stems, full mixes, diagnostics, plots, and optional cached intermediates

Responsibilities:
- file I/O
- stem export
- debug dumps
- CLI integration

## Non-Goals For The First Pass

- A biologically complete simulation of every anatomical detail.
- Real-time synthesis.
- Perfectly realistic timbre on day one.
- Replacing the score generator and vocal-motor schema at the same time as the renderer rewrite.

## Guiding Principles

- Keep score-to-motor translation deterministic and testable.
- Keep acoustic simulation separable from language and score generation concerns.
- Preserve chunk-level timing and speaker segmentation.
- Allow standalone speaker files or inline speaker metadata without changing the rendering interfaces.
- Prefer explicit intermediate artifacts over hidden implicit realization.
- Treat symbolic vocal motor as a supported authoring and interchange format, not just a transient internal detail.
- Keep compilation separate from simulation so symbolic semantics and acoustic semantics can evolve independently.
- Build a path for progressively higher-fidelity simulation without invalidating early assets and tests.

## Proposed Deliverables

- A new score-to-vocal-motor translator module.
- A new vocal-motor compiler module.
- A new acoustic simulation module that consumes `VocalMotorControl`.
- A renderer orchestration layer that can run either:
  - score -> vocal motor only
  - vocal motor -> compiled controls only
  - vocal motor -> audio only
  - score -> vocal motor -> compiled controls -> audio
- Fixtures and tests for each stage.
- Documentation for the motor-control interpretation contract.

## Phase Plan

## Phase 0: Freeze Interfaces And Assumptions

Goal:
- Agree on what the score-to-motor boundary means before implementing translation logic.

Work:
- Define the intended semantic interpretation of each field in `VocalMotorControl`.
- Decide which score features must survive translation in the first pass:
  - upper/lower notes
  - clacks
  - ornaments
  - expression curves
  - subtitles
  - provenance metadata
- Decide that `VocalMotorControl` may freely use the full symbolic expression system already defined in the schema.
- Define a separate compilation stage that expands symbolic references and lowers them into executable control code, potentially using SymPy code generation facilities.
- Decide what "speaker-specific" non-time-varying simulation parameters belong in shared speaker metadata versus renderer configuration.
- Identify schema extensions needed so vocal motor can carry score metadata/subtitles and speaker simulation metadata without ad hoc side channels.
- Define the common chunk structure shared between score and vocal motor.

Exit criteria:
- A written mapping table from score constructs to vocal-motor constructs.
- A first-pass renderer contract documented in code comments or docs.
- A written list of required schema additions or clarifications for speaker metadata, subtitle carry-through, and compilation semantics.

## Phase 1: Define The Score-To-Vocal-Motor Mapping

Goal:
- Create a concrete realization model from symbolic score events to motor-control channels.

Work:
- Specify how `upper_notes` and `lower_notes` map onto left/right syrinx control.
- Specify how score pitch becomes motor parameters:
  - direct target frequency controls
  - inferred labial tension/adduction trajectories
  - or a hybrid target-plus-inverse-model approach
- Specify how `ExpressionCurve` channels map into motor space:
  - `volume`
  - `brightness`
  - `noisiness`
  - `roughness`
  - `color`
- Specify clack mapping into jaw position plus clack closures.
- Specify how score subtitles and score-level metadata are preserved in vocal motor output.
- Specify the shared chunk fields that should live in a common chunk definition used by both score and vocal motor.
- Specify note transitions:
  - legato
  - onset ramps
  - release ramps
  - ornament realization
- Define chunk-local and cross-chunk continuity rules for the same speaker.
- Define how speaker metadata participates in translation:
  - pitch-to-tension mapping
  - pitch-to-adduction/abduction mapping
  - tract defaults
  - clack timing and hardness defaults
  - clack mechanical profile
- Defer speaker-level variability specifications to a later pass.

Recommended implementation shape:
- a pure translation module, likely `src/pipeline/score_to_vocal_motor.py`
- deterministic functions returning schema-valid `VocalMotorControl`
- a small configuration object for renderer assumptions that are not in the score itself

Exit criteria:
- A design-level mapping document or module docstring.
- At least one hand-authored example showing score input and vocal-motor output.

## Phase 2: Implement A Minimal Deterministic Translator

Goal:
- Produce valid `VocalMotorControl` output from `FitherScoreV2` without depending on the acoustic simulator.

Work:
- Implement chunk-by-chunk translation.
- Preserve speaker IDs and embedded or external speaker definitions.
- Preserve score subtitles and relevant provenance metadata in the vocal-motor artifact.
- Emit valid `Signal` objects for each required motor channel.
- Realize note timing into piecewise or analytic control curves.
- Generate jaw-clack events from score clacks.
- Add validation that translator output respects chunk duration and same-speaker non-overlap constraints.

Suggested first-pass simplifications:
- symmetric left/right syrinx behavior for dyads unless score data explicitly calls for asymmetry
- simple tract defaults with only a few expression-driven deviations
- fixed onset/release envelopes
- simple ornament realization rules

Exit criteria:
- `score -> vocal_motor` conversion working on fixtures and generated scores.
- New tests covering translation of notes, clacks, expression curves, and speaker handling.

## Phase 3: Build A Symbolic Control Compiler

Goal:
- Turn symbolic `VocalMotorControl` into an executable control bundle that the simulator can evaluate efficiently and reproducibly.

Work:
- Expand `ExpressionContext` references and shared symbolic signals.
- Define the compiled-control interface:
  - exported numeric functions of `t`
  - organized by speaker, chunk, and channel
  - loadable by the simulator through `dlopen`
- Evaluate whether SymPy C or C++ code generation is the right first implementation path for producing the shared library.
- Define how approved `fvmath` variability functions are lowered and linked into the compiled library.
- Decide the ABI details for the generated `.so`:
  - symbol naming
  - function signatures
  - chunk/channel lookup
  - initialization and teardown hooks if needed

Exit criteria:
- a compilable vocal-motor fixture using the full symbolic feature set currently supported by the schema
- a clear decision on the first shared-library backend
- a draft ABI for exported control functions

## Phase 4: Build A Reference Acoustic Simulator

Goal:
- Turn `VocalMotorControl` into audio with a simple but principled offline simulator.

Work:
- Implement a frame-based or sample-based simulator interface, for example:
  - evaluate control signals at simulation time
  - convert control states into source parameters
  - synthesize source signals
  - apply tract filtering and transient events
  - mix per speaker
- Start with a reduced acoustic model:
  - tonal whistle sources for the two syrinx sides
  - noise source controlled by abduction/aperture/noisiness
  - clack impulse model
  - simple resonant filtering for tract color
- Keep simulator outputs inspectable:
  - source-only stems
  - filter-only plots or diagnostics
  - per-channel control traces

Recommended implementation shape:
- `src/speech/acoustic_simulator.py`
- explicit render settings object
- offline render entry point returning buffers and optional diagnostics

Exit criteria:
- deterministic WAV output from a vocal-motor fixture
- basic tests for timing, duration, silence, clack audibility, and speaker separation

## Phase 5: Close The Loop Between Translator, Compiler, And Simulator

Goal:
- Make sure the translator produces motor controls that the simulator interprets stably and musically.

Work:
- Tune control ranges and default channel baselines.
- Add regression fixtures for representative utterance types:
  - single syllable
  - multi-syllable line
  - dense clack sequence
  - overlapping different-speaker chunks
  - contrasting speaker characteristic tunes
- Add debug tooling:
  - score view
  - vocal-motor view
  - compiled-control view
  - acoustic render view
- Compare score intent against realized acoustics:
  - pitch tracking
  - amplitude contour
  - event timing

Exit criteria:
- a stable end-to-end path from dialogue/score generation through audio rendering
- enough diagnostics that tuning problems are attributable to translation, compilation, or simulation

## Phase 6: Replace The Legacy Renderer Surface

Goal:
- Move user-facing tools onto the new renderer while preserving a staged fallback story.

Work:
- Replace or wrap the current `src/speech/renderer.py` entry points.
- Update `firtool` to support:
  - score-only export
  - vocal-motor export
  - compiled-control export
  - acoustic render export
  - debug diagnostics export
- Decide whether to keep a fast symbolic renderer for smoke tests and quick iteration.
- Add caching so score-to-motor, motor-to-compiled-controls, and compiled-controls-to-audio can be rerun independently.

Exit criteria:
- CLI and scripts can render through the new pipeline.
- Old MIDI-centric rendering path is either removed or explicitly retained as a debug backend.

## Phase 7: Fidelity And Research Iteration

Goal:
- Improve biological and acoustic realism without destabilizing the pipeline boundary.

Possible work:
- richer inverse mapping from pitch targets to syringeal motor controls
- speaker-specific tract and timbre parameters
- non-symmetric control of the two whistle lines
- physically motivated resonator models
- better transient and turbulence models
- calibration against desired acoustic descriptors
- richer symbolic variability and noise models

Exit criteria:
- realism improvements happen behind stable score-to-motor and motor-to-audio interfaces

## Proposed Module Boundaries

- `src/pipeline/score_to_vocal_motor.py`
  - score-to-motor translation
- `src/speech/vocal_motor_compiler.py`
  - symbolic expansion, lowering, compilation, and shared-library generation
- `src/speech/acoustic_simulator.py`
  - `dlopen` of compiled controls and audio rendering
- `src/cli/firtool.py`
  - orchestration, export flow, and CLI-facing entry points
- existing schema modules remain the data contracts, with a future shared chunk definition likely living in `src/schemas/common.py`

## Recommended Testing Strategy

### Unit Tests

- score event to motor signal conversion
- ornament realization
- expression-curve mapping
- signal segmentation and sub-segmentation behavior
- simulator source generation and filter behavior

### Schema Tests

- translated vocal-motor outputs validate against `VocalMotorControl`
- inline and external speaker definitions survive translation unchanged

### Golden Fixture Tests

- stable score fixture -> stable vocal-motor fixture
- stable vocal-motor fixture -> stable diagnostic render summary
- optionally stable audio-feature summaries rather than raw waveform byte equality

### Integration Tests

- dialogue -> score -> vocal motor
- vocal motor -> compiled controls
- vocal motor -> audio
- dialogue -> score -> vocal motor -> compiled controls -> audio

## Open Questions

### Score-To-Motor Semantics

- Should `VocalMotorControl` represent directly executable low-level controls, or a mid-level articulatory plan that a separate compiler further lowers?
- How much of pitch realization should be explicit in vocal motor versus inferred by the simulator from tension/adduction/aperture relationships?
- Are `upper_notes` and `lower_notes` intended to map rigidly to left/right syrinx sides, or should side assignment be configurable per speaker or per chunk?
- How should score ornaments map into motor control:
  - as explicit modulation in motor channels
  - as higher-level acoustic instructions
  - or both?
- What score metadata must be preserved in vocal motor as first-class fields rather than external provenance?

### Signal Representation

- Should translated motor controls prefer analytic expressions, piecewise segments, or sampled signals?
- Do we want a canonical signal-normalization pass before simulation?
- Should `ExpressionContext.signals` be used aggressively for reuse, or should translator output be mostly fully expanded?
- Which approved `fvmath` library functions are needed for stochastic definitions such as quaver, jitter, or noise processes?
- How should those library functions map into generated compiled code in the first backend?

### Speaker Modeling

- Which speaker attributes belong in shared `Speaker` metadata versus renderer configuration?
- Should shared speaker definitions become the primary home for nearly all non-time-varying acoustic simulation parameters?
- How should speaker metadata encode pitch-to-tension mappings, pitch-to-adduction/abduction mappings, tract defaults, and clack profiles?
- Should standalone speaker files eventually include anatomical parameters for the simulator?

### Acoustic Simulation

- What acoustic model is the intended first target:
  - pragmatic signal model
  - simplified source-filter model
  - more physical biomechanical model?
- What time resolution is needed for stable clacks and whistle modulation?
- Do we render directly to PCM, or through an intermediate per-speaker/per-source representation?
- What outputs should count as first-class diagnostics?

### Pipeline And Tooling

- Should the repository keep a fast non-physical renderer for quick previews and tests?
- Should `VocalMotorControl` be saved as a normal user-facing artifact, or mainly an internal cache/debug format?
- What is the desired contract for chunk boundaries across the score-to-motor and motor-to-audio stages?
- How should external speaker-file references be resolved in CLI tools and batch rendering?
- What should the common chunk definition contain for subtitles and metadata shared across score and vocal motor?
- How much of the compilation pipeline should be user-visible as a stored artifact?

## Recommended Near-Term Next Steps

1. Write the score-to-vocal-motor mapping table for every current score field.
2. Draft the shared chunk definition for score and vocal motor, including subtitle and metadata fields.
3. Draft speaker schema additions for pitch-to-tension, pitch-to-adduction/abduction, and clack profile data.
4. Define the initial approved `fvmath` function library for variability and modulation.
5. Implement `src/pipeline/score_to_vocal_motor.py` for a minimal deterministic translation pass.
6. Add one fixture pair: score fixture and expected vocal-motor fixture.
7. Defer the final `.so` ABI draft until the simulation system is chosen.

## Success Criteria

The plan succeeds if the repository ends up with:

- a stable intermediate representation between score generation and rendering
- a renderer architecture that separates translation bugs from acoustic-model bugs
- a path to better realism without reworking score generation again
- tests and diagnostics that make the pipeline debuggable instead of opaque
