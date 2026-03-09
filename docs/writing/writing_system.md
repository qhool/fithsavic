Fither Writing System (Revised Summary)

## 1. General principle

The Fither writing system is a **radial phonographic script**.

Each word is written around a **central anchor point**, from which strokes radiate outward. Each stroke represents **one whistle nucleus** of the spoken language. 

Because the spoken language is organized around **biphonic whistle intervals**, the script encodes **acoustic relationships** rather than alphabetic segments.

Thus the script is best described as a **radial syllabic phonography**.

---

# 2. Word structure

Every word begins with a **central anchor mark**.

```
•
```

From this point, **radial strokes (radians)** extend outward.

Each radial represents one syllable nucleus.

A word therefore forms a **star-like cluster**.

```
   ╱
╲  •  ──
   ╲
```

Clusters form compact visual units that resemble **flowers, starbursts, or diagrams**. 

---

# 3. Radial structure

Each radial contains **three phonological components**.

From center outward:

```
anchor → stem → separation mark → onset marker
```

Properties encoded:

| Feature         | Encoding location |
| --------------- | ----------------- |
| tone relation   | stroke curvature  |
| tone separation | mid-segment mark  |
| onset clack     | terminal mark     |

---

# 4. Tone relation (stroke curvature)

The relationship between the two whistle tones determines **stroke curvature**.

| Tone relation    | Representation       |
| ---------------- | -------------------- |
| parallel tones   | straight radial      |
| converging tones | clockwise arc        |
| diverging tones  | counterclockwise arc |

Curves are gentle arcs rather than sharp bends. 

---

# 5. Tone separation (mid-segment marks)

Tone separation is encoded by **a mark placed along the radial**, approximately two-thirds of the way from the anchor.

Four separation classes exist:

| Tone separation | Mark               |
| --------------- | ------------------ |
| narrow          | none               |
| medium          | crosshatch         |
| wide            | outward-pointing V |
| very wide       | inward-pointing V  |

Examples:

```
•────────
•────X───
•────V>──
•────<V──
```

These marks lie **on the stroke itself**, not near the anchor.

This improves legibility and avoids crowding near the center.

---

# 6. Onset consonants (clacks)

Clack onsets are represented by **terminal markers at the outer end of the radial**.

Possible values:

| onset      | terminal mark       |
| ---------- | ------------------- |
| null onset | plain stroke end    |
| soft clack | small tick or notch |
| hard clack | triangular wedge    |

Examples:

```
•──────
•──────┤
•──────▶
```

Placing the onset at the distal end makes it visually distinct from tone marks.

---

# 7. Syllable ordering around the anchor

Multi-syllable words distribute strokes around the anchor.

A typical ordering:

```
start position: 6 o’clock
then clockwise
```

Example sequence:

```
6 → 4 → 3 → 2 → 12 → 10 → 9 → 8
```

This creates a predictable **angular progression of syllables**.

---

# 8. Visual pattern of words

Roots typically carry onset marks, while suffixes often lack them.

Typical visual structure:

```
onset-marked radial + several plain radials
```

This makes the **root syllable visually prominent**.

---

# 9. Writing direction

Text flows **between anchors**, not within them.

Direction:

```
bottom → top
```

Reasons include ergonomic stroke motion and avoiding interference with previously written glyphs. 

---

# 10. Spacing

Spacing rules:

* each word has **one anchor**
* anchors are separated by moderate gaps
* strokes do not intrude into neighboring word space

These rules preserve cluster legibility.

---

# 11. Writing motion

Writing follows a repeated motion:

1. place anchor
2. draw first radial
3. rotate slightly around anchor
4. draw next radial
5. repeat

This produces **short wrist rotations rather than long strokes**. 

---

# 12. Computational representation

Each radial can be represented with a small parameter set.

```
Radial
  angle
  curvature
  separation
  onset
```

Cluster structure:

```
Cluster
  anchor
  radials[]
```

This representation is well suited to **procedural rendering or SVG generation**.

---

# 13. Overall visual character

Written text appears as fields of **radial clusters**, each resembling a small diagram.

```
•✶   •✷   •✸
```

The script therefore visually reflects the structure of the spoken language:
**sound radiates outward → writing radiates outward.**