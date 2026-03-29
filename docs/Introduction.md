# Introduction to the Fithers

The Fithers are an imagined intelligent paravian-descended species whose communication system, body design, and writing traditions are tightly connected. Their spoken language is built around dual whistle tones and percussive clacks, and their script reflects that same structure through radial word-clusters.

This documentation set describes the Fithers as a coherent whole: a theropod-like body plan with bird-adjacent sound production, a whistle-based agglutinative language, a radial writing system, and a set of machine-readable formats for transliteration and synthesis.

## The species at a glance

Fithers are modeled as close relatives of birdward paravian theropods rather than as conventional mammals or humanoids. That matters because their body plan explains the rest of the system:

* they retain a bipedal theropod stance and tail-based balance
* they evolve a three-digit manipulative forelimb rather than a primate hand
* they produce sound through a bird-like syrinx and beak-based clacks

As a result, their language is not organized around vowel-like resonant speech. It is organized around whistle pairs, timing, interval geometry, and short percussive closures.

## Spoken language

The Fither spoken language uses a two-part sound system:

* **whistle nuclei** carry the main lexical contrasts
* **clack onsets** mark certain syllables, especially roots

Each nucleus is a dyad: two simultaneous whistle tones. Meaning depends primarily on three properties:

* interval width
* contour relation
* timing/prosodic context

Absolute pitch is comparatively free. The upper tone tends to carry clause-level melody, while the interval between upper and lower tones carries lexical identity. That makes the language sound musical to human ears while still behaving like a structured linguistic system.

The language is also agglutinative. Words are built from roots and suffixes, and the root is often the syllable most likely to carry an onset clack.

## Prosody and discourse

Clause meaning is layered above lexical syllables through tune prosody. Tune classes encode things like:

* statement vs. question vs. command
* evidential stance
* emphasis, surprise, contrast, or continuation

The docs distinguish between two related representations:

* **tune prosody** as the acoustic melodic realization
* **mood clusters** in romanization as the abstract discourse interpretation

This separation lets the same lexical material be represented both in a human-readable transliteration and in a machine-oriented score format.

## Writing system

The writing system is a radial phonographic script. A written word is a compact cluster built around a central anchor mark. Each syllable is rendered as an outward radial stroke whose form reflects spoken structure:

* curvature corresponds to tone relation
* a mid-stroke mark corresponds to interval/separation class
* a terminal onset marker corresponds to clack type

Words therefore appear as compact starburst-like units. Text is laid out in columns, proceeding bottom to top and right to left.

The numeral system develops from similar geometric principles and is documented separately.

## Lexicon and semantic structure

The lexical material is organized around a motion-first predicate structure. Core primitives describe direction, transition, contact, entry, exit, pursuit, release, and related event geometries. Broader meaning is built by combining these primitives into larger lexical families and derivational patterns.

This makes the lexicon systematic rather than arbitrary: the root inventory, primitive dictionary, and semantic hierarchy are all intended to line up with the phonological and morphological design.

## Representation pipeline

The docs support several layers of representation:

* spoken-language description
* romanized transcription
* writing-system rendering
* score-oriented machine format for synthesis

In practical terms, the intended flow is:

```text
spoken structure
    -> romanization
    -> score generation / rendering
    -> SVG, MIDI, MusicXML, audio, or corpus formats
```

## Where to read next

If you are new to the project, the most useful reading order is:

1. `reference/biology/` for the species body plan and sound-production constraints
2. `reference/language/Fither-Spoken-Language.md` for the core phonological system
3. `reference/language/Romanization.md` and `reference/language/Tune-prosody.md` for transcription and discourse marking
4. `reference/writing/writing_system.md` for the visual script
5. `reference/language/Fither-Score-Format.md` for structured synthesis/rendering data
6. `reference/lexicon/` for roots, semantic primitives, and conceptual inventories
