# Test Suite Guide

## Scope
This file applies to `tests/`.

## Expectations
- Prefer targeted tests near the changed subsystem.
- Keep schema-boundary tests separate from runtime-behavior tests when possible.
- Add regression coverage for any bug fix or refactor that changes translation/rendering behavior.

## High-Value Test Files
- `test_schema_models.py`: schema compatibility and validation
- `test_signal_symbolics.py`: signal/context symbolic behavior
- `test_score_generator.py`: dialogue -> score behavior
- `test_score_to_vocal_motor.py`: score -> vocal motor translation
- `test_audio_renderer.py`: score rendering output behavior

## Commands
- Full suite: `./.venv/bin/python -m pytest`
- One file: `./.venv/bin/python -m pytest tests/<file>.py`

## Fixtures
- Keep reusable serialized examples in `tests/fixtures/`.
- If runtime behavior changes but the wire format should remain stable, prefer adjusting assertions before rewriting fixtures.
