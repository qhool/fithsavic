# Docs Overview

This directory is organized into a few coarse groups so design work, API notes,
and stable reference material stay separated.

## Start here

### [`Introduction.md`](./Introduction.md)

Broad overview of the Fithers, their body plan, spoken language, writing system, and representation pipeline.

## Structure

### [`design/`](./design/)

Working design notes. Stable design docs live directly under `design/`, while
provisional or in-flight material lives under `design/planning/`.

### [`api/`](./api/)

Reserved for API and file-format documentation. Kept flat for now.

### [`reference/`](./reference/)

Longer-lived technical and world/reference material.

### [`reference/biology/`](./reference/biology/README.md)

Species design, morphology, locomotion, and manipulation mechanics.

### [`reference/language/`](./reference/language/README.md)

Spoken-language structure, prosody, romanization, interval classes, and score-format specifications.

### [`reference/writing/`](./reference/writing/README.md)

Writing-system documentation and numeral-system design.

### [`reference/lexicon/`](./reference/lexicon/README.md)

Primitive semantics, root inventories, and dictionary-style lexical references.

## Planning Notes

### [`audio-rendering-plan.md`](./design/planning/audio-rendering-plan.md)

Multi-phase plan for the new score-to-vocal-motor and vocal-motor-to-acoustic rendering pipeline.

### [`vocal-motor-field-interpretation.md`](./design/planning/vocal-motor-field-interpretation.md)

Phase 0 working interpretation of the current vocal-motor schema and its likely extension points.

### [`shared-chunk-schema.md`](./design/planning/shared-chunk-schema.md)

Draft of the common chunk definition to be shared by score and vocal motor.

### [`speaker-simulation-metadata.md`](./design/planning/speaker-simulation-metadata.md)

Draft of the next speaker-schema additions for static simulation parameters.

### [`Acoustic-Simulation-Design.tex`](./design/planning/acoustics/Acoustic-Simulation-Design.tex)

LaTeX design note for the first-pass acoustic simulator, including the reduced
source-filter equations and simulator assumptions that complement the rendering
plan.

### [`compiled-vocal-motor-toolkit-integration.md`](./design/planning/compiled-vocal-motor-toolkit-integration.md)

Compatibility note for feeding compiled vocal-motor channels into the native
simulator, waveguide/modal targets, and FEniCSx-style finite-element backends,
including dynamic-linking constraints.
