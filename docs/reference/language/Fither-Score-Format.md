# Fither Score Format Specification

**Format name:** `fither-score-v1`
**Purpose:** structured representation of Fither speech suitable for synthesis, audio rendering, or downstream analysis/export.

The format encodes:

* whistle dyads (the phonological nuclei)
* onset clacks
* syllable contours
* harmonic interval classes
* clause-level tune prosody
* multiple speakers and their acoustic characteristics

Lexical identity is carried by the dyad geometry; clause meaning by tune prosody. 
Interval classes correspond to simple harmonic ratios. 

---

# 1 Top-level structure

```json
{
  "format": "fither-score-v1",
  "global": { ... },
  "speakers": { ... },
  "utterances": [ ... ]
}
```

| field        | type   | required | description                    |
| ------------ | ------ | -------- | ------------------------------ |
| `format`     | string | yes      | must equal `"fither-score-v1"` |
| `global`     | object | yes      | rendering parameters           |
| `speakers`   | object | yes      | speaker definitions            |
| `utterances` | array  | yes      | ordered speech events          |

---

# 2 Global parameters

```json
"global": {
  "tempo_bpm": 72,
  "ticks_per_beat": 480,
  "concert_a_hz": 440
}
```

| field            | type    | description         |
| ---------------- | ------- | ------------------- |
| `tempo_bpm`      | number  | timing tempo        |
| `ticks_per_beat` | integer | temporal resolution |
| `concert_a_hz`   | number  | tuning reference    |

Time is expressed in **ticks**.

---

# 3 Speakers

`speakers` is a map keyed by speaker ID.

```json
"speakers": {
  "S1": { ... },
  "S2": { ... }
}
```

Each speaker object defines synthesis parameters.

---

## 3.1 Speaker object

```json
{
  "id": "S1",
  "name": "Adult",
  "channel": 1,
  "instrument": "flute",
  "base_register_midi": 79,

  "whistle_timbre": { ... },

  "clack_timbre": { ... }
}
```

| field                | type    | description                      |
| -------------------- | ------- | -------------------------------- |
| `id`                 | string  | speaker identifier               |
| `name`               | string  | descriptive label                |
| `channel`            | integer | MIDI or audio channel            |
| `instrument`         | string  | whistle voice                    |
| `base_register_midi` | integer | pitch center for tune generation |

---

## 3.2 Whistle timbre

```json
"whistle_timbre": {
  "attack_ms": 40,
  "release_ms": 80,
  "vibrato_cents": 8,
  "vibrato_hz": 5.5
}
```

| field           | type   | description      |
| --------------- | ------ | ---------------- |
| `attack_ms`     | number | envelope attack  |
| `release_ms`    | number | envelope release |
| `vibrato_cents` | number | vibrato depth    |
| `vibrato_hz`    | number | vibrato rate     |

---

## 3.3 Clack timbre

```json
"clack_timbre": {
  "instrument": "woodblock",
  "hard_midi": 76,
  "soft_midi": 77,
  "gain_db": -8
}
```

| field        | type    | description              |
| ------------ | ------- | ------------------------ |
| `instrument` | string  | percussion type          |
| `hard_midi`  | integer | MIDI note for hard clack |
| `soft_midi`  | integer | MIDI note for soft clack |
| `gain_db`    | number  | relative amplitude       |

---

## 3.4 Speaker timbral differentiation

Speakers may be distinguished using **instrument assignments**.

Typical mapping examples:

| speaker role      | instrument |
| ----------------- | ---------- |
| adult storyteller | oboe       |
| child listener    | flute      |
| narrator          | alto flute |
| excited speaker   | piccolo    |

This does not represent literal vocal differences but helps listeners track speakers when rendering dialogue.

Because the language already resembles **musical whistle tones**, instrument mapping integrates naturally with synthesis.

---

# 4 Utterances

Each utterance corresponds to **one clause spoken by one speaker**.

```json
{
  "id": "u1",
  "speaker": "S1",
  "start_tick": 0,
  "text": "⁗ k= q>″′ = <",
  "mood": "statement_reported",
  "tune": { ... },
  "words": [ ... ],
  "duration_ticks": 1720
}
```

| field            | type    | description             |
| ---------------- | ------- | ----------------------- |
| `id`             | string  | utterance identifier    |
| `speaker`        | string  | speaker ID              |
| `start_tick`     | integer | start time              |
| `text`           | string  | romanized transcription |
| `mood`           | string  | mood classification     |
| `tune`           | object  | clause prosody          |
| `words`          | array   | words in utterance      |
| `duration_ticks` | integer | computed duration       |

---

# 5 Tune object

Tune represents **clause-level prosody**.

```json
"tune": {
  "class": "T4",
  "contour": "fall",
  "terminal": "high",
  "range": "wide",
  "timing": "delayed_fall",
  "anchor_points": [
    { "pos": 0.0, "upper_midi": 88 },
    { "pos": 0.45, "upper_midi": 89 },
    { "pos": 1.0, "upper_midi": 82 }
  ],
  "mood_cluster": "⟦.\">⟧"
}
```

| field           | type   | description               |
| --------------- | ------ | ------------------------- |
| `class`         | string | tune class identifier     |
| `contour`       | enum   | pitch trajectory          |
| `terminal`      | enum   | final pitch state         |
| `range`         | enum   | pitch span                |
| `timing`        | enum   | alignment                 |
| `anchor_points` | array  | pitch interpolation nodes |
| `mood_cluster`  | string | original notation         |

---

## 5.1 Anchor points

```json
{ "pos": 0.35, "upper_midi": 87 }
```

| field        | type    | description                 |
| ------------ | ------- | --------------------------- |
| `pos`        | number  | normalized position (0–1)   |
| `upper_midi` | integer | pitch of upper whistle tone |

The renderer interpolates the upper tone across the clause.

---

# 6 Words

```json
{
  "romanized": "q>″′",
  "syllables": [ ... ]
}
```

| field       | type   | description     |
| ----------- | ------ | --------------- |
| `romanized` | string | input word      |
| `syllables` | array  | syllable events |

---

# 7 Syllables

```json
{
  "onset": "soft",
  "contour": "diverging",
  "width": 2,
  "duration_ticks": 360,
  "clack_offset_ticks": 0,
  "whistle_offset_ticks": 25
}
```

| field                  | type    | description    |
| ---------------------- | ------- | -------------- |
| `onset`                | enum    | clack type     |
| `contour`              | enum    | dyad movement  |
| `width`                | integer | harmonic class |
| `duration_ticks`       | integer | duration       |
| `clack_offset_ticks`   | integer | clack timing   |
| `whistle_offset_ticks` | integer | whistle start  |

---

# 8 Onset types

| value   | meaning       |
| ------- | ------------- |
| `none`  | no clack      |
| `soft`  | soft clack    |
| `hard`  | hard clack    |
| `close` | closure onset |

---

# 9 Contour types

| value        | meaning           |
| ------------ | ----------------- |
| `parallel`   | constant interval |
| `converging` | interval narrows  |
| `diverging`  | interval widens   |

---

# 10 Width classes

Width corresponds to harmonic dyads. 

| class | ratio | interval       |
| ----- | ----- | -------------- |
| 0     | 1:1   | unison         |
| 1     | 6:5   | minor third    |
| 2     | 4:3   | perfect fourth |
| 3     | 3:2   | perfect fifth  |
| 4     | 2:1   | octave         |

---

# 11 Rendering algorithm

For each syllable:

1. Determine **upper pitch** from tune interpolation.
2. Compute **lower pitch** from interval class.
3. Apply contour shaping:

   * parallel → constant interval
   * converging → interval shrinks
   * diverging → interval expands
4. Emit whistle dyad for duration.
5. Emit clack event if onset present.

---

# 12 Minimal valid score

```json
{
  "format": "fither-score-v1",
  "global": {
    "tempo_bpm": 72,
    "ticks_per_beat": 480,
    "concert_a_hz": 440
  },
  "speakers": {
    "S1": {
      "id": "S1",
      "channel": 1,
      "instrument": "flute",
      "base_register_midi": 79,
      "whistle_timbre": {},
      "clack_timbre": {}
    }
  },
  "utterances": []
}
```

---

# 13 Romanized input for score generators

A common input format for score generation is **speaker-marked romanized dialogue**.

Example input:

```text
S1: q<′ k″ = ⟦.>⟧
S2: < k<′ ⟦?0⟧
```

Processing steps:

1. read line
2. extract speaker ID
3. parse utterance
4. generate syllable events
5. attach tune based on mood cluster

Pseudo-pipeline:

```text
romanized dialogue
        ↓
parser
        ↓
fither-score JSON
        ↓
renderer
        ↓
audio / corpus / downstream export
```

---

# 14 Romanization parsing rules

To convert romanized text to syllables:

Algorithm:

1. split words by spaces
2. parse syllables left-to-right
3. detect components by symbol class

Symbol classes:

```text
onset: k q
contour: < >
width: ′ ″ ‴ ⁗  or numeric substitutes
placeholder: =
```

Parsing rule:

```text
[onset?][contour?][width?]
```

If none are present, syllable must be `=`.

This produces deterministic syllable segmentation.

---

# 15 Intended processing pipeline

Typical pipeline:

```
romanized text
        ↓
score generator script
        ↓
fither-score JSON
        ↓
renderer
        ↓
audio / WAV
```
