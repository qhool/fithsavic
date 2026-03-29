# Compiled Vocal-Motor Toolkit Integration

## Purpose

This note describes how a compiled `fither-vocal-motor-control-v1` bundle could
be integrated into the simulation-toolkit targets already discussed in the
repository:

- native C++ reduced-order source-filter simulation
- waveguide or modal-resonator acoustic simulation
- FEniCSx / finite-element acoustic simulation

It also makes the dynamic-linking question explicit: where a compiled control
bundle can realistically be used as a dynamically linked module, where it can
only be used through a wrapper, and where it should not be treated as an
in-process plugin boundary.

This document complements:

- [`audio-rendering-plan.md`](./audio-rendering-plan.md)
- [`vocal-motor-field-interpretation.md`](./vocal-motor-field-interpretation.md)
- [`Acoustic-Simulation-Design.tex`](./acoustics/Acoustic-Simulation-Design.tex)

## What The Compiled Bundle Needs To Expose

Regardless of toolkit, the compiled vocal-motor layer should present the same
logical information:

- chunk metadata:
  - chunk ID
  - speaker ID
  - absolute start time
  - duration
- scalar channel evaluation over chunk-local time `t`
- explicit event access for jaw clacks
- optional block evaluation for efficient sampling

At minimum, the simulator side needs:

- `respiration.air_sac_pressure_drive`
- `respiration.expiratory_drive`
- `respiration.inspiratory_brake`
- `syrinx_left.*`
- `syrinx_right.*`
- `upper_tract.laryngeal_aperture`
- `tongue.*`
- `jaw.position`
- `jaw.clacks`

## Recommended ABI Shape

The most portable boundary is a C ABI, even if the bundle is generated from C++
or loaded by C++ code.

Suggested shape:

```c
int fsv_bundle_api_version(void);
int fsv_chunk_count(void);
int fsv_channel_count(void);

const struct fsv_chunk_desc* fsv_chunks(void);
const char* fsv_channel_name(int channel_index);

double fsv_eval_channel(int chunk_index, int channel_index, double t_local);

int fsv_eval_channel_block(
    int chunk_index,
    int channel_index,
    double t0,
    double dt,
    int sample_count,
    double* out_values
);

int fsv_clack_count(int chunk_index);
const struct fsv_clack_event* fsv_clacks(int chunk_index);
```

Why this shape:

- C++ simulators can `dlopen` it directly.
- Python can use `ctypes`, `cffi`, or a small extension wrapper.
- FEniCSx-side drivers can sample it outside the solver kernels.
- block evaluation prevents excessive call overhead for high-rate sampling.

The generated implementation can still be produced from SymPy C or C++ codegen.
The important part is that the exported surface is stable and C-callable.

## Toolkit Summary

| Target | How compiled channels fit | Dynamically linked module? | Notes |
| --- | --- | --- | --- |
| Native C++ reduced-order simulator | Direct per-sample or block-sampled control evaluation | Yes, this is the cleanest target | Best near-term fit |
| Waveguide / modal-resonator engine | Direct control sampling into source and resonator parameters | Yes | Same ABI as native reduced-order path |
| FEniCSx with Python driver | Python samples compiled controls and feeds coefficient/boundary arrays into the solver | Yes, but through a Python wrapper rather than raw `dlopen` in UFL | Good research backend, weaker plugin story |
| FEniCSx with C++ driver | Driver can `dlopen` controls and map them to time-varying coefficients | Maybe | Feasible if sampling happens at the driver layer, not inside generated form code |
| Finite-element geometry-remeshing path | Controls drive moving boundaries or reparameterized geometry | Maybe, but expensive and operationally awkward | Better as a later research path |

## 1. Native C++ Reduced-Order Simulator

This is the best match for the compiled-control concept.

Integration shape:

- simulator `dlopen`s the compiled bundle
- simulator resolves exported function pointers once at startup
- per audio block or per sample, it requests channel values for active chunks
- clack events are pulled as event lists and scheduled directly

Why it fits well:

- the simulator already owns the time-stepping loop
- channel values are scalar and cheap to sample
- no impedance mismatch with symbolic PDE frameworks
- speaker separation and chunk activation can be handled at the host level

Dynamic-linking answer:

- Yes
- This should be treated as the reference dynamic-loading target

Recommended calling pattern:

- prefer block evaluation for continuous channels
- use metadata once at startup
- query clack events once per chunk, not every sample

## 2. Waveguide Or Modal-Resonator Engine

This target has essentially the same control-ingestion story as the reduced
source-filter simulator.

Compiled channels would map to:

- syringeal channels -> source oscillators, valve states, or excitation gains
- respiration channels -> source-pressure or flow terms
- tract and tongue channels -> resonator frequencies, damping, or waveguide areas
- jaw/clack -> transient excitation events or contact impulses

Dynamic-linking answer:

- Yes
- The same shared-library ABI can be reused with little or no change

Main caveat:

- if the engine uses vectorized block processing, single-sample callback traffic
  will be too expensive
- this is another reason to include block-evaluation entry points in the ABI

## 3. FEniCSx With Python Driver

This is the most realistic finite-element integration path if the repository
wants a research-grade PDE backend without forcing the whole simulator to become
a C++-only application immediately.

Integration shape:

- Python loads the compiled control module with `ctypes`, `cffi`, or a small
  Python extension
- the driver samples compiled controls at the solver timestep or quadrature
  update schedule
- sampled values are copied into coefficient fields, boundary values, or source
  parameters used by the FEniCSx solve

Compiled channels most naturally become:

- time-varying source terms
- boundary fluxes
- boundary impedances
- material or damping coefficients
- low-dimensional geometry-control parameters owned by the driver

Dynamic-linking answer:

- Yes, but not in the same sense as the native C++ case
- the control bundle can be a shared library
- the practical integration point is the Python host layer, not raw dynamic
  loading inside UFL-generated kernels

Important limitation:

- the compiled control bundle should not be treated as something UFL itself will
  symbolically call during form compilation
- instead, the host updates numeric state that the solver consumes

Implication:

- FEniCSx is a viable consumer of a dynamically linked control bundle
- FEniCSx is not the place where the control ABI should be invented

## 4. FEniCSx With C++ Driver

This is the strongest finite-element option if the long-term goal is a compiled,
non-Python runtime. It is also more operationally complex.

Integration shape:

- a C++ host executable links against FEniCSx
- the host `dlopen`s the compiled vocal-motor bundle
- the host advances the acoustic solve and updates solver-side coefficients from
  the control bundle

Dynamic-linking answer:

- Maybe
- technically yes at the driver boundary
- effectively no if the plan is to inject dynamic callbacks directly into
  generated assembly code or form expressions

The workable pattern is:

- keep `dlopen` at the outer driver layer
- sample controls there
- push plain numeric values or arrays into the solver

The non-workable pattern is:

- treating the compiled bundle as if it were a drop-in plugin that the FEM form
  language will invoke arbitrarily deep inside element kernels

## 5. Finite-Element Geometry Updates

If the vocal-motor channels eventually drive tract-shape changes in a
finite-element solver, there are two broad strategies:

1. controls update coefficients on a fixed mesh
2. controls drive geometry deformation, mesh motion, or remeshing

The first strategy is compatible with the compiled-bundle ABI now.

The second strategy is much harder:

- moving-mesh or remeshing logic lives outside the control bundle
- geometry update cadence is solver-driven, not audio-sample-driven
- the host has to decide how normalized tongue, jaw, and aperture values map
  into actual geometry operations

Dynamic-linking answer:

- Maybe, but the dynamic module only solves the scalar-control part
- the expensive mesh-management logic still belongs to the host toolkit layer

## Mapping The Current Channels Into Toolkit Responsibilities

The compiled channels should be treated as low-dimensional control inputs, not
as a complete simulation state.

Recommended split:

- compiled control bundle owns:
  - time-dependent scalar signals
  - event timing
  - speaker/chunk metadata
- toolkit host owns:
  - timestep policy
  - state integration
  - geometry and mesh representation
  - solver memory and data movement
  - file I/O and diagnostics

Channel-to-host mapping:

- respiration:
  - pressure, flow, or excitation-strength parameters
- syrinx:
  - oscillator frequency, valve state, source gain, turbulence gating
- upper tract and tongue:
  - resonator coefficients, waveguide areas, boundary impedance, or geometry controls
- jaw:
  - tract opening proxy plus clack-event scheduling

## Recommended Dynamic-Linking Policy

The repository should distinguish between two different questions:

1. Can the compiled vocal-motor bundle be emitted as a dynamically linked module?
2. Can a given toolkit consume that module directly as its primary plugin surface?

Recommended answers:

- Native C++ reduced-order simulator:
  - Yes / Yes
- Waveguide or modal engine:
  - Yes / Yes
- FEniCSx Python driver:
  - Yes / Mostly, through a wrapper
- FEniCSx C++ driver:
  - Yes / Only at the driver boundary
- FEM geometry-remeshing backend:
  - Yes / Only for scalar controls, not for full geometry logic

## Recommendation

The shared-library contract should be designed around the native C++ simulator
and waveguide/modal targets first.

That means:

- keep the ABI C-shaped and block-sample friendly
- treat dynamic loading as a first-class requirement for native simulators
- treat FEniCSx as a consumer of sampled numeric controls, not as the place that
  defines the control ABI

This keeps the compiled vocal-motor layer portable across the toolkit targets we
have discussed, while avoiding a backend-specific ABI that only fits one solver
stack.

## Alternative Analysis Without A `dlopen` Constraint

The earlier sections assume that the compiled vocal-motor bundle should be a
shared library that a simulator can load dynamically. If that constraint is
removed, the design space becomes broader and, for some backends, cleaner.

The key shift is:

- the control compiler no longer has to target one runtime packaging format
- each simulation backend can choose the compilation and linkage model that best
  matches its execution model

Under this assumption, ``compiled vocal motor'' should be understood as:

- generated source code
- generated object files or static libraries
- generated backend-specific wrappers
- pre-sampled control tables
- or a complete backend-specific executable

depending on what the host simulator can consume most naturally.

## Packaging Modes Once Dynamic Loading Is Optional

### 1. Generated Source Compiled Into The Simulator Build

Shape:

- compiler emits C or C++ translation units for the specific dialogue or speaker
- backend build directly compiles those sources into the simulator executable

Good fit for:

- native C++ reduced-order simulator
- waveguide / modal engines
- C++ finite-element drivers

Why it helps:

- no plugin ABI needed at runtime
- compiler can inline aggressively
- backend can use native types and templates instead of a flat plugin boundary
- easier to express block evaluators or fused update kernels

Main cost:

- every new dialogue or control bundle triggers a compile/link step

### 2. Per-Dialogue Standalone Executable

Shape:

- compiler generates sources for one dialogue
- backend build produces one executable containing both simulator and controls
- output artifacts are rendered by running that executable offline

Good fit for:

- offline rendering backends
- research solvers where reproducibility matters more than quick incremental reruns

Why it helps:

- simplest deployment model for batch rendering
- no runtime dependency resolution for control modules
- easy to archive a self-contained render binary for reproducibility

Main cost:

- least reusable for interactive iteration
- binary size and compile time scale with render count

### 3. Per-Speaker Compiled Units Plus A Generic Mixer

Shape:

- compiler emits one control unit per speaker and perhaps one small chunk table
- a generic simulator binary links or embeds those speaker control units
- host mixer handles dialogue overlap and final render composition

Good fit for:

- dialogue-heavy renders with repeated speaker assets
- cases where speaker-local controls are the stable reuse unit

Why it helps:

- better reuse than a pure per-dialogue binary
- speaker-local code can be cached
- overlapping dialogue assembly stays in a generic layer

Main cost:

- chunk scheduling and cross-speaker coordination still need a host layer
- less attractive if most renders are one-off anyway

### 4. Backend Wrapper Over Pre-Sampled Control Tables

Shape:

- compiler resolves symbolic channels into sampled arrays at backend timestep or
  at a chosen control rate
- simulator consumes tables rather than executable control functions

Good fit for:

- Python-hosted FEniCSx flows
- finite-element experiments where coefficient updates already happen on a fixed
  solver schedule
- backends where host/runtime FFI overhead matters more than storage

Why it helps:

- no function-call boundary during the solve
- easy to inspect and serialize
- often simpler than forcing a PDE driver to call generated control code

Main cost:

- loses some elegance of an analytic control representation
- control-rate choices become part of the artifact contract

### 5. Backend-Native JIT Or Code-Generation Path

Shape:

- compiler lowers vocal-motor channels into the target backend's preferred
  generated-code form
- backend then compiles the whole system in its own pipeline

Good fit for:

- specialized solvers with established codegen workflows
- long-term finite-element research backends

Why it helps:

- avoids fighting the backend's architecture
- generated controls can be fused into solver-side update code

Main cost:

- highest implementation complexity
- weakest portability across backends

## Backend-Specific Recommendations Without `dlopen`

| Target | Best packaging without `dlopen` | Per-dialogue build? | Per-speaker build? | Notes |
| --- | --- | --- | --- | --- |
| Native C++ reduced-order simulator | generated C++ compiled directly into simulator | Yes, very good fit | Yes | Cleanest near-term route |
| Waveguide / modal-resonator engine | generated C++ or static library linked into engine | Yes | Yes | Block-evaluated tables also viable |
| FEniCSx with Python driver | pre-sampled tables or Python extension wrapper | Sometimes | Sometimes | Prefer host-side data updates over function callbacks |
| FEniCSx with C++ driver | generated source or static library linked into driver | Yes | Yes | Better than inventing a plugin ABI |
| Finite-element moving-geometry backend | backend-specific generated source plus host geometry logic | Maybe | Maybe | Geometry policy remains host-owned |

## Native C++ Reduced-Order Simulator

Without a dynamic-loading requirement, this backend should usually prefer one of
two modes:

- compile generated control C++ directly into the render binary for one dialogue
- compile per-speaker control units and reuse them across renders

Per-dialogue build is attractive when:

- the simulator is strictly offline
- each render is a batch artifact
- aggressive optimization and simplification are desirable

Per-speaker build is attractive when:

- the same speaker controls recur across many dialogue renders
- the scheduling layer remains generic

For this backend, removing `dlopen` is mostly a simplification.

## Waveguide Or Modal Backend

This backend also benefits from direct compilation rather than a plugin
boundary.

Preferred modes:

- generated C++ linked directly into the engine
- static library of control evaluators plus a generic audio engine
- pre-sampled control blocks if the engine is deeply block-based

The main decision here is not dynamic versus static loading. It is:

- do we want executable analytic control functions inside the engine, or
- do we want pre-sampled control-rate blocks that the engine interpolates

For highly vectorized or SIMD-friendly engines, sampled control blocks may be
cleaner than one function call per channel per sample.

## FEniCSx With Python Driver

Once dynamic loading is no longer a requirement, this backend often stops
wanting executable control code at all.

The practical options become:

- compiler emits sampled control arrays on the solver timestep grid
- compiler emits a compact numerical table plus metadata
- compiler emits a Python extension only if analytic evaluation is genuinely
  needed at runtime

This is usually better than:

- generating a shared object and calling it repeatedly through `ctypes` during a
  tight time-stepping loop

Why:

- solver cadence is usually much slower than audio sample rate
- coefficient and boundary updates are already host-managed
- data tables are easier to checkpoint, debug, and compare across runs

Recommendation for this backend:

- prefer table compilation first
- use compiled callable code only when profiling proves tables are inadequate

## FEniCSx With C++ Driver

This backend benefits significantly from removing the plugin assumption.

Preferred modes:

- generated source compiled straight into the driver
- generated static library linked into the driver build
- generated coefficient-update kernels specialized to the chosen PDE model

This avoids the awkward middle ground where the driver dynamically loads control
code but still has to translate everything into solver-owned numeric arrays.

In this setting, per-dialogue builds are often reasonable because:

- the solve is already expensive
- compile time is small relative to the full simulation budget
- tightly specialized coefficient-update code may be worth it

Per-speaker builds are reasonable only if the host keeps a stable geometry and
driver structure while swapping speaker-specific source or boundary laws.

## Finite-Element Geometry Or Remeshing Backend

Removing the `dlopen` constraint helps here, but only partially.

The hard part of this backend is not how to load the control code. It is how to
turn low-dimensional vocal-motor controls into:

- mesh motion
- geometry parameter updates
- remeshing policies
- state transfer across mesh changes

The most suitable packaging modes are:

- per-dialogue generated source that is compiled together with the host geometry
  update logic
- pre-sampled geometry-control schedules

This backend is the least helped by any plugin-style abstraction. The geometry
policy is so backend-specific that the control compiler should likely emit a
backend-adapter layer rather than a generic runtime module.

## When Whole-Simulator Compilation Is The Right Choice

Compiling the entire simulator for a specific dialogue is a good idea when:

- rendering is strictly offline
- the backend is expensive enough that compile time is negligible
- reproducibility matters
- optimizer visibility across controls and solver code is valuable
- deployment simplicity matters more than reuse

This is especially plausible for:

- reduced-order C++ offline rendering
- modal / waveguide research backends
- FEniCSx C++ research drivers

It is less attractive for:

- interactive tooling
- rapid authoring loops
- many tiny render variants where compilation dominates runtime

## When Per-Speaker Compilation Is The Right Choice

Compiling controls per speaker is attractive when:

- speaker-local source and tract behavior are the main specialization point
- chunks and dialogue scheduling remain generic
- the same speaker assets recur across many renders

This works best when the backend naturally separates:

- speaker-local excitation/filter code
- dialogue-global timing and mixing

It works less well when:

- most control variation is chunk-specific rather than speaker-specific
- geometry changes are highly utterance-dependent

## When Tables Are Better Than Code

Some backends should prefer compiled tables over compiled executable functions.

Tables are often better when:

- the solver already runs on a coarse or fixed timestep
- host-side coefficient updates dominate
- the backend is Python-driven
- debugging and checkpointing matter

This is especially relevant for:

- FEniCSx Python workflows
- geometry-control schedules for moving-boundary experiments

In those cases, the right compilation target may be:

- `VocalMotorControl` -> resolved control tables -> backend driver

rather than:

- `VocalMotorControl` -> shared object -> function calls inside the backend

## Revised Recommendation

If `dlopen` is no longer a requirement, the repository should stop treating one
shared-library ABI as the universal target for every backend.

A better strategy is:

1. keep one common semantic contract for channels, chunks, and clacks
2. allow multiple compilation products from the same symbolic vocal-motor input:
   - generated C++ source
   - static library or object files
   - pre-sampled control tables
   - full per-dialogue backend executable
3. choose the packaging per backend:
   - native C++ and waveguide/modal: generated C++ or static linking
   - FEniCSx Python: sampled tables first
   - FEniCSx C++: generated source or static linking
   - moving-geometry FEM: backend-specific adapter generation

That gives each simulator backend a more natural integration path than forcing
all of them through the same dynamic-module boundary.
