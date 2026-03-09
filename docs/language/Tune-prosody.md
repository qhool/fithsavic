### 1. Role of tune prosody

Tune prosody operates **above the lexical whistle nuclei** and encodes clause-level meaning such as:

* mood (statement, question, command, contrast)
* evidential stance (seen, inferred, reported, remembered)
* emphasis or intensity

It applies to the **entire predicate**, not to individual morphemes.

Structure of a spoken clause:

```text
[MOTION][DOMAIN][DERIV…][OBJ][SUBJ]  +  TUNE
```

The tune is realized as a **continuous pitch trajectory across the sequence of nuclei**.

---

# 2. Acoustic model

Each lexical nucleus is a **two-tone whistle pair**.

```text
(low , high)
```

The **high tone carries the tune**.
The **low tone encodes lexical interval geometry**.

Conceptually:

```text
(high_tune(t) , high_tune(t) − Δ)
```

where

* `high_tune(t)` = pitch of the clause melody
* `Δ` = lexical interval (width + convergence/divergence)

So listeners perceive:

```text
upper pitch line → prosodic tune
interval geometry → lexical identity
```

This keeps prosody and lexical contrasts independent.

---

# 3. Tune classification

Tunes are defined by three parameters:

```text
(contour, terminal pitch, range)
```

### Contour

| contour     | description   |
| ----------- | ------------- |
| level       | steady        |
| rise        | upward        |
| fall        | downward      |
| rise–fall   | peak          |
| fall–rise   | dip           |
| double-rise | two-step rise |

### Terminal pitch

| terminal | interpretation    |
| -------- | ----------------- |
| high     | open / unresolved |
| low      | closed / resolved |

### Range

| range  | effect                   |
| ------ | ------------------------ |
| narrow | neutral                  |
| wide   | emphatic / strong stance |

---

# 4. Core tune classes

| class | contour     | terminal | typical use             |
| ----- | ----------- | -------- | ----------------------- |
| T1    | level       | low      | neutral statement       |
| T2    | level       | high     | continuation            |
| T3    | fall        | low      | assertion               |
| T4    | fall        | high     | reflective / remembered |
| T5    | rise        | high     | question                |
| T6    | rise        | low      | uncertainty             |
| T7    | rise–fall   | low      | command                 |
| T8    | rise–fall   | high     | strong emphasis         |
| T9    | fall–rise   | high     | contrast                |
| T10   | fall–rise   | low      | correction              |
| T11   | double-rise | high     | surprise                |
| T12   | double-rise | low      | speculation             |

---

# 5. Evidential encoding

Evidential meaning is layered onto the tune using **range and timing** rather than new contours.

Example mapping:

| evidential        | cue          |
| ----------------- | ------------ |
| direct perception | narrow range |
| inferred          | late peak    |
| reported          | wide range   |
| remembered        | delayed fall |

Thus:

```text
contour → mood
range/timing → evidential
```

---

# 6. Notation for tunes

A compact symbolic notation can represent the tune class.

Structure:

```text
[ contour | terminal | range ]
```

Symbols:

**Contours**

```
–  level
↑  rise
↓  fall
∧  rise–fall
∨  fall–rise
⇑  double-rise
```

**Terminal**

```
L  low terminal
H  high terminal
```

**Range**

```
n  narrow
w  wide
```

Example notation:

```text
[↑ H n]
```

meaning:

* rising contour
* high terminal
* narrow range

This corresponds to a **neutral question tune**.

---

# 7. Example predicate with tune

Predicate nuclei:

```
<″ q″ = <
```

“you hunt it”

### Statement

```
<″ q″ = <   [↓ L n]
```

assertion.

### Question

```
<″ q″ = <   [↑ H n]
```

“are you hunting it?”

### Command

```
<″ q″ = <   [∧ L w]
```

“hunt it!”

---

# 8. Writing system integration

Written form:

```
[cluster glyph]  [mood/evidential mark]
```

The tune symbol (e.g., `[↑Hn]`) is written beside the cluster, while the cluster itself continues to represent only the lexical nuclei.

---

# 9. Summary

Tune prosody works by:

1. letting the **upper tone of each whistle pair trace the clause melody**
2. keeping **lexical contrasts in the interval between tones**
3. classifying melodies by **contour, terminal pitch, and range**
4. encoding **mood through contour** and **evidential stance through range/timing**

This provides a compact system of about **10–12 tune classes** that can combine with the existing lexical phonology without interference.

---

# 10. Relationship between tune classes and mood clusters

The romanization system represents clause mood using **sentence-final mood clusters**.
Tune prosody represents the **acoustic realization** of these functions.

The two systems correspond systematically.

| tune class | contour          | typical function        | default mood cluster |
| ---------- | ---------------- | ----------------------- | -------------------- |
| T1         | level-low        | neutral statement       | ⟦.⟧                  |
| T2         | level-high       | continuation            | ⟦.0⟧                 |
| T3         | fall-low         | strong assertion        | ⟦.^⟧                 |
| T4         | fall-high        | remembered / reflective | ⟦.>⟧                 |
| T5         | rise-high        | neutral question        | ⟦?0⟧                 |
| T6         | rise-low         | uncertain statement     | ⟦.~⟧                 |
| T7         | rise-fall-low    | command                 | ⟦!⟧                  |
| T8         | rise-fall-high   | emphatic statement      | ⟦.^*⟧                |
| T9         | fall-rise-high   | contrast                | ⟦.:⟧                 |
| T10        | fall-rise-low    | correction              | ⟦.^:⟧                |
| T11        | double-rise-high | surprise                | ⟦?*⟧                 |
| T12        | double-rise-low  | speculation             | ⟦.~>⟧                |

Mood clusters represent **abstract pragmatic interpretation**, while tune classes describe **acoustic melody**.

Multiple clusters may map to the same tune class depending on context.

---

# 11. Child-directed speech

When addressing juveniles, speakers commonly modify prosody.

Typical changes:

* wider pitch range
* slower syllable timing
* exaggerated contour shapes

These changes increase perceptual clarity while preserving lexical interval structure.

The underlying phonological contrasts remain unchanged.
