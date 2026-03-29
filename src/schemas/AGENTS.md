# Schema Layer Guide

## Scope
This file applies to `src/schemas/`.

## Purpose
These files define data validation and JSON wire formats. They are not the main runtime API.

## Rules
- Keep classes suffixed with `Data`.
- Keep logic focused on validation, normalization, and serialization concerns.
- Do not add translation/business logic here if it can live in `src/core/speech_models.py` or a runtime module.
- Preserve backward-compatible JSON shapes unless a deliberate schema migration is being made.

## When Editing
- Check any paired runtime model updates in [`src/core/speech_models.py`](/home/josh/devel/fithsavic/src/core/speech_models.py).
- Update fixture-based tests in `tests/test_schema_models.py` when schema behavior changes.
