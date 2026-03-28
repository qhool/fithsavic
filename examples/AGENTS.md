# Examples Guide

## Scope
This file applies to `examples/`.

## Purpose
This directory holds sample inputs and supporting example assets, not authoritative fixtures for tests.

## Conventions
- `.fir` files should remain human-readable and useful as demos.
- Speaker definitions for examples should live under `examples/speakers/`.
- Prefer standalone speaker files over combined speaker bundles when examples are meant to demonstrate per-speaker references.
- Keep example assets representative of the current pipeline, but do not overfit them to tests.

## Related Behavior
- `examples/sample_dialogue.fir` is the main end-to-end sample.
- The score generator can load per-speaker JSON definitions from front matter `speakers.<id>.path`.
