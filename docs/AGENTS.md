# Documentation Guide

## Scope
This file applies to `docs/`.

## Purpose
Docs here mix reference material and working design notes. Keep the distinction clear.

## Conventions
- Stable reference docs belong under `reference/`.
- Active planning notes belong under `design/planning/`.
- Keep `api/` reserved for contract, entry-point, and file-format docs.
- Prefer updating existing planning docs when extending an active thread instead of creating overlapping notes.

## Current Planning Documents
- `design/planning/audio-rendering-plan.md`
- `design/planning/vocal-motor-field-interpretation.md`
- `design/planning/shared-chunk-schema.md`
- `design/planning/speaker-simulation-metadata.md`
- `design/planning/compiled-vocal-motor-toolkit-integration.md`
- `design/planning/acoustics/Acoustic-Simulation-Design.tex`

## Editing Guidance
- Keep docs aligned with the current runtime/schema split.
- When documenting pipeline boundaries, refer to runtime models first and schema artifacts second.
