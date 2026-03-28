# Repository Guide

## Scope
This file applies to the whole repository unless a deeper `AGENTS.md` overrides it.

## Project Shape
- `src/`: executable code for parsing, score generation, symbolic speech models, translation to vocal motor, rendering, and CLI entry points
- `src/schemas/`: Pydantic data models only
- `tests/`: pytest suite
- `examples/`: sample `.fir` inputs, templates, and speaker definition files
- `docs/`: design notes, language docs, and rendering plans
- `generated/`: output artifacts; do not treat as source of truth

## Architectural Rules
- Runtime code should go through [`src/speech_models.py`](/home/josh/devel/fithsavic/src/speech_models.py), not directly through schema classes.
- Schema `*Data` classes are serialization boundaries. Keep business logic out of `src/schemas/`.
- Prefer extending the symbolic/runtime model layer before adding ad hoc schema manipulation in other modules.
- Keep generated/example data in `examples/` or `tests/fixtures/`, not in `generated/`.

## Common Commands
- Install Python deps: `pip install -r requirements.txt`
- Run all tests: `./.venv/bin/python -m pytest`
- Run a focused test file: `./.venv/bin/python -m pytest tests/test_score_to_vocal_motor.py`
- Quick syntax check: `./.venv/bin/python -m py_compile <files...>`
- End-to-end CLI: `./firtool examples/sample_dialogue.fir --out-dir generated`

## Editing Guidance
- Prefer small, local changes that preserve the schema/runtime boundary.
- When changing behavior, update or add pytest coverage in the same pass.
- Do not rely on files under `generated/` for validation; regenerate outputs instead.

## Current Hot Areas
- `score -> vocal motor` translation is in active flux.
- `speech_models` is the public runtime façade.
- Acoustic simulation planning currently lives in `docs/Audio-Rendering-Plan.md`.
