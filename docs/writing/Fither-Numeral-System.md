# 1. Numeric base

The system ultimately functions as a **base-32 positional system**.

This arises naturally from the geometry of the writing system:

* radial strokes around an anchor
* multiple stroke types
* multiple orientations

The system evolved from a simpler stage and was later expanded.

---

# 2. Historical development

## Early stage: simple radial counting

The earliest stage likely used a **single radial stroke type**.

Representation:

* **dot alone = zero**
* **one radial line = 1**
* **two lines = 2**
* …
* **seven lines = 7**

Over time this was simplified into a system where **only the final stroke was drawn**, rather than cumulative strokes.

Thus the orientation of a single stroke encoded values **1–7**.

---

## Expanded stage

The system then expanded by introducing **different stroke types**.

Each stroke type represents a **block of eight values**.

Conceptually:

| stroke type | value range |
| ----------- | ----------- |
| type A      | 0–7         |
| type B      | 8–15        |
| type C      | 16–23       |
| type D      | 24–31       |

Within each block, **orientation of the radian encodes the exact value**.

Thus a single stroke encodes numbers **0–31**.

---

# 3. Zero

Zero is represented as a **dot alone**.

This is visually identical to the anchor mark used for words, but context distinguishes the two.

In numeric contexts:

```
•
```

represents **0**.

---

# 4. Digit structure

Each digit therefore consists of:

* **stroke type** (block of eight)
* **orientation** (specific value within that block)

The representation is compact and visually consistent with the general radial writing system.

---

# 5. Positional notation

The system is **positional**.

Numbers are written using sequences of digits, each representing powers of **32**.

Example structure (conceptual):

```
[digit] [digit] [digit]
```

representing:

```
32²   32¹   32⁰
```

The exact layout relative to the radial glyph system was not finalized.

---

# 6. Visual integration with the script

Because digits are radial strokes, they visually harmonize with ordinary writing.

However, numbers are treated as **separate glyph units**, not as radial clusters around anchors.

They appear more like **single-stroke characters** arranged linearly in the text flow.

---

# 7. Practical advantages

This system offers several useful properties:

* compact representation
* natural compatibility with radial stroke writing
* efficient representation of larger values
* clear visual distinction between number blocks

The choice of base-32 is also well suited to computation and grouping.

---

# 8. Open questions

Several aspects of numeric notation were not finalized.

These remain design questions rather than established features.

### Digit orientation mapping

The precise mapping between **radial direction and numeric value** has not been fixed.

Questions include:

* whether directions correspond to fixed angular sectors
* whether rotation follows the same clockwise ordering used for syllables

---

### Layout within text

It has not been determined whether numbers:

* follow the same **bottom-to-top text direction**, or
* use a different orientation.

---

### Multi-digit formatting

The system does not yet specify:

* separators
* grouping conventions
* punctuation for large numbers

---

### Arithmetic notation

No conventions were established for:

* addition or subtraction symbols
* multiplication notation
* division notation
* fractions
* negative numbers
* exponents

---

### Measurement systems

Units, measurement notation, and scientific notation were not discussed.

---

### Integration with radial glyph layout

The relationship between **numeric glyphs and the radial word structure** remains open.

Possible questions include:

* whether numbers ever appear inside radial glyph clusters
* whether they always appear linearly

---

# Summary

The Fither numeral system is:

* **base-32**
* **positional**
* represented using **radial stroke glyphs**

Key features:

* **dot = zero**
* **stroke orientation = value within a block**
* **stroke type = block of eight values**
* **digits combine positionally in base-32**

Many secondary conventions—arithmetic notation, measurement notation, and layout rules—remain intentionally unspecified.
