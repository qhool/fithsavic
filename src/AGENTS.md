# Source Tree Guide

## Scope
This file applies to everything under `src/`, except where a deeper `AGENTS.md` overrides it.

## Module Responsibilities
- `speech_models.py`: runtime/domain model façade; preferred API for non-schema code
- `schemas/`: Pydantic data definitions and validation only
- `score_generator.py`: parsed dialogue -> runtime score
- `score_to_vocal_motor.py`: runtime score -> runtime vocal motor
- `audio_renderer.py`: score-driven audio/MIDI rendering
- `audacity_labels.py`: label export
- `romanization.py`: `.fir` / romanization parsing and runtime models

## Rules
- Do not import schema classes into general runtime modules unless you are working inside `speech_models.py`.
- If a new concept needs both runtime and schema forms, add the runtime-facing API in `speech_models.py` and keep schema conversion there.
- Prefer symbolic `Signal` composition over hand-built expression strings.
- Keep transforms, coefficient matrices, and mapping definitions centralized instead of scattering constants through procedural code.
- Keep Conda/FEniCSx machine-local paths out of `src/`; use the root local config and documentation instead.

## Validation
- For runtime changes, run the narrowest relevant tests first, then the full suite if behavior crosses module boundaries.
