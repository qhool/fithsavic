Below is a **full current specification** for the romanization / transliteration system, including:

* lexical syllable notation
* word spacing
* sentence-final mood clusters
* Unicode and ASCII variants
* optional numeral substitution for **pitch-width / separation**

This keeps **lexical phonology** separate from **utterance-level tune/mood**, which matches the language design so far.  

---

## 1. Scope

The transliteration has **two layers**:

### Lexical layer

Encodes the phonemic content of words:

* onset clack
* whistle contour
* pitch-width / separation

### Mood layer

Encodes utterance-level tune categories as an **abstract sentence-final cluster**, not the literal tune.

So:

```text
[word] [word] [word] ⟦mood cluster⟧
```

---

## 2. Word separation

Use **space** between words.

```text
k″<′ >‴ q⁗
```

No punctuation is needed between syllables inside a word, because each syllable has at least one overt symbol.

---

## 3. Lexical syllable structure

A syllable has this abstract structure:

```text
[onset?][contour?][width?]
```

Where:

* onset is optional
* contour is omitted when parallel
* width is omitted when narrow
* if all three would otherwise be omitted, write `=`

This gives a deterministic parse.

---

## 4. Onset symbols

These represent the word-initial clack category. Clacks are mainly word-initial in the language design. 

| meaning    | Unicode | ASCII   |
| ---------- | ------- | ------- |
| hard clack | `k`     | `k`     |
| soft clack | `q`     | `q`     |
| null onset | omitted | omitted |

Examples:

```text
k
q>
<′
```

---

## 5. Contour symbols

These encode the relation between the two whistle tones.

| meaning    | Unicode                        | ASCII                          |
| ---------- | ------------------------------ | ------------------------------ |
| parallel   | omitted, or `=` only if needed | omitted, or `=` only if needed |
| converging | `<`                            | `<`                            |
| diverging  | `>`                            | `>`                            |

Rule:

* **parallel is unmarked**
* use `=` only for the syllable that would otherwise be empty: null onset + narrow + parallel

Examples:

| phonology                      | notation |
| ------------------------------ | -------- |
| null onset, narrow, parallel   | `=`      |
| null onset, narrow, converging | `<`      |
| null onset, narrow, diverging  | `>`      |
| hard clack, narrow, parallel   | `k`      |
| hard clack, narrow, diverging  | `k>`     |

---

## 6. Pitch-width / separation symbols

These encode the distance between the two whistle tones. This corresponds to the script’s separation marking.  

### Primary Unicode set

| meaning   | Unicode |
| --------- | ------- |
| narrow    | omitted |
| small     | `′`     |
| medium    | `″`     |
| wide      | `‴`     |
| very wide | `⁗`     |

### ASCII-safe set

| meaning   | ASCII   |
| --------- | ------- |
| narrow    | omitted |
| small     | `'`     |
| medium    | `''`    |
| wide      | `'''`   |
| very wide | `''''`  |

### Numeral substitute set

Allowed as an alternate notation for width:

| meaning   | numeral                                       |
| --------- | --------------------------------------------- |
| narrow    | omitted or `0` only if you explicitly want it |
| small     | `1`                                           |
| medium    | `2`                                           |
| wide      | `3`                                           |
| very wide | `4`                                           |

Recommended rule:

* in ordinary lexical transliteration, keep **narrow omitted**
* use numerals only as substitutes for the tick series
* do **not** use `0` in normal running text unless you specifically want a pedagogical form

So these are equivalent:

| Unicode | ASCII  | Numeric |
| ------- | ------ | ------- |
| `′`     | `'`    | `1`     |
| `″`     | `''`   | `2`     |
| `‴`     | `'''`  | `3`     |
| `⁗`     | `''''` | `4`     |

---

## 7. Lexical syllable examples

| meaning                          | Unicode | ASCII     | numeric-alt |
| -------------------------------- | ------- | --------- | ----------- |
| null onset, narrow, parallel     | `=`     | `=`       | `=`         |
| null onset, small, parallel      | `′`     | `'`       | `1`         |
| null onset, medium, parallel     | `″`     | `''`      | `2`         |
| null onset, narrow, converging   | `<`     | `<`       | `<`         |
| null onset, small, converging    | `<′`    | `<’`/`<'` | `<1`        |
| null onset, wide, diverging      | `>‴`    | `>'''`    | `>3`        |
| hard clack, narrow, parallel     | `k`     | `k`       | `k`         |
| hard clack, medium, parallel     | `k″`    | `k''`     | `k2`        |
| hard clack, very wide, diverging | `k>⁗`   | `k>''''`  | `k>4`       |
| soft clack, small, converging    | `q<′`   | `q<'`     | `q<1`       |

---

## 8. Word examples

### Unicode-preferred

```text
k″<′>‴
```

### ASCII-safe

```text
k''<'>'''
```

### Numeric substitute

```text
k2<1>3
```

All three parse as:

* `k″` / `k2`
* `<′` / `<1`
* `>‴` / `>3`

Another example:

### Unicode

```text
= >′ q⁗
```

### ASCII

```text
= >' q''''
```

### Numeric

```text
= >1 q4
```

---

## 9. Parsing rule

Words are parsed left-to-right into syllables by symbol class.

A syllable may begin with:

* onset letter: `k q`
* contour sign: `< >`
* width sign: ticks / numerals
* placeholder: `=`

That is why no syllable separator is needed.

---

## 10. Mood marking: general principle

Mood is encoded by a **sentence-final bracket cluster**.

This does **not** represent the actual tune contour phonetically.
It represents the **abstract mood analysis/category** associated with the tune.

Structure:

```text
sentence ⟦cluster⟧
```

ASCII variant:

```text
sentence [[cluster]]
```

Recommended:

* use **Unicode double brackets** when available
* use `[[...]]` in plain ASCII contexts

---

## 11. Mood cluster architecture

The cluster is combinatorial. It contains symbols from a small set of orthogonal dimensions.

General template:

```text
⟦ACT BIAS FORCE KNOW DISC⟧
```

Not all slots must be filled.

Practical order:

1. speech act
2. expectation / bias
3. force
4. epistemic / knowledge status
5. discourse stance

So a typical cluster might be:

```text
⟦?+^⟧
⟦!~⟧
⟦.">⟧
⟦?-:⟧
```

---

## 12. Mood cluster brackets

| meaning            | Unicode | ASCII |
| ------------------ | ------- | ----- |
| open mood cluster  | `⟦`     | `[[`  |
| close mood cluster | `⟧`     | `]]`  |

Examples:

```text
⟦?+⟧
[[?+]]
```

---

## 13. Speech-act symbols

This is the core illocution class.

| meaning                  | Unicode | ASCII |
| ------------------------ | ------- | ----- |
| assertion / statement    | `.`     | `.`   |
| question                 | `?`     | `?`   |
| directive                | `!`     | `!`   |
| evaluative / exclamative | `‼`     | `!!`  |

Notes:

* `.` means declarative/assertive act in general
* `?` means interrogative
* `!` means directive class broadly: suggestion, request, command, prohibition, etc.
* `‼` is for expressive/evaluative force when that is primary

---

## 14. Bias / expectation symbols

These are especially useful with questions, but can also apply to directives or assertions.

| meaning                       | Unicode | ASCII |
| ----------------------------- | ------- | ----- |
| positive expectation          | `+`     | `+`   |
| negative expectation          | `-`     | `-`   |
| neutral / unknown expectation | `0`     | `0`   |

Typical uses:

| cluster | meaning                  |
| ------- | ------------------------ |
| `⟦?+⟧`  | question expecting “yes” |
| `⟦?-⟧`  | question expecting “no”  |
| `⟦?0⟧`  | neutral/open question    |

---

## 15. Force / strength symbols

These indicate degree of force, certainty, pressure, or insistence.

| meaning              | Unicode | ASCII   |
| -------------------- | ------- | ------- |
| weak / softened      | `~`     | `~`     |
| normal               | omitted | omitted |
| strong / intensified | `^`     | `^`     |

Typical uses:

| cluster | meaning                             |
| ------- | ----------------------------------- |
| `⟦!~⟧`  | suggestion / mild urging            |
| `⟦!⟧`   | request / ordinary directive        |
| `⟦!^⟧`  | strong command / must               |
| `⟦?-^⟧` | strongly negatively-biased question |

---

## 16. Knowledge-status / evidential symbols

These encode epistemic stance.

| meaning                     | Unicode | ASCII |
| --------------------------- | ------- | ----- |
| inferred                    | `>`     | `>`   |
| reported                    | `"`     | `"`   |
| obvious / shared / manifest | `=`     | `=`   |

Examples:

| cluster           | meaning                                                       |
| ----------------- | ------------------------------------------------------------- |
| `⟦.>⟧`            | inferred statement                                            |
| `⟦."⟧`            | reported statement                                            |
| `⟦.?=⟧` or `⟦?=⟧` | question about something assumed mutually available / obvious |

Because `>` already exists in lexical notation, keeping mood material inside brackets prevents ambiguity.

---

## 17. Discourse-stance symbols

These manage the discourse function of the utterance.

| meaning                       | Unicode            | ASCII                    |
| ----------------------------- | ------------------ | ------------------------ |
| rhetorical                    | `:`                | `:`                      |
| confirmation-seeking          | `;`                | `;`                      |
| surprise / counterexpectation | `!` overlay or `*` | `*` recommended in ASCII |

Recommended specification:

### Unicode-preferred

| meaning              | Unicode |
| -------------------- | ------- |
| rhetorical           | `:`     |
| confirmation-seeking | `;`     |
| surprise             | `*`     |

### ASCII

same:

| meaning              | ASCII |
| -------------------- | ----- |
| rhetorical           | `:`   |
| confirmation-seeking | `;`   |
| surprise             | `*`   |

Examples:

| cluster | meaning                          |
| ------- | -------------------------------- |
| `⟦?:⟧`  | rhetorical question              |
| `⟦?;⟧`  | confirmation question            |
| `⟦?+*⟧` | surprised positive-bias question |
| `⟦.*⟧`  | surprised assertion              |

I recommend `*` for surprise rather than another exclamation-like symbol, because it stacks well and stays visually distinct.

---

## 18. Canonical order inside mood clusters

To keep clusters readable, use this order:

```text
ACT BIAS FORCE KNOW DISC
```

Examples:

```text
⟦?+^;⟧
⟦!-~⟧   ← not ideal order
⟦!-~⟧   should be normalized to ⟦!-~⟧ only if you treat - as bias before force
```

Better normalized examples:

* `⟦?+;⟧` question, expects yes, confirmation-seeking
* `⟦?-:⟧` rhetorical question expecting no
* `⟦!~⟧` suggestion
* `⟦!^⟧` strong command
* `⟦.-"⟧` awkward; better `⟦."-⟧` if you want a negatively framed reported assertion

If you want strict normal form, use:

```text
ACT → BIAS → FORCE → KNOW → DISC
```

---

## 19. Interpreting common directive clusters

This gives the sort of degree distinctions you wanted.

| cluster | interpretation                  |
| ------- | ------------------------------- |
| `⟦!~⟧`  | I suggest / mild recommendation |
| `⟦!⟧`   | request / do this               |
| `⟦!^⟧`  | strong command / you must       |
| `⟦!-~⟧` | I suggest you not               |
| `⟦!-⟧`  | don’t / negative directive      |
| `⟦!-^⟧` | you must not / prohibition      |
| `⟦!+⟧`  | expectation of compliance       |
| `⟦!+^⟧` | strong expectation / obligation |

That last pair lets you capture things like “I expect you will” versus “you must.”

---

## 20. Interpreting common question clusters

| cluster | interpretation                                |
| ------- | --------------------------------------------- |
| `⟦?0⟧`  | neutral/open question                         |
| `⟦?+⟧`  | expects positive answer                       |
| `⟦?-⟧`  | expects negative answer                       |
| `⟦?;⟧`  | confirmation request                          |
| `⟦?:⟧`  | rhetorical question                           |
| `⟦?+;⟧` | “right?” / expecting yes, asking confirmation |
| `⟦?-;⟧` | “surely not?”                                 |
| `⟦?+*⟧` | surprised positive-bias question              |
| `⟦?-*⟧` | surprised negative-bias question              |

---

## 21. Interpreting common assertion clusters

| cluster | interpretation                               |
| ------- | -------------------------------------------- |
| `⟦.⟧`   | neutral statement                            |
| `⟦.^⟧`  | emphatic assertion                           |
| `⟦.~⟧`  | tentative assertion                          |
| `⟦.>⟧`  | inferred statement                           |
| `⟦."⟧`  | reported statement                           |
| `⟦.=⟧`  | obvious/shared statement                     |
| `⟦.*⟧`  | surprised assertion                          |
| `⟦.^=⟧` | strongly asserted obvious/shared proposition |

---

## 22. Full example sentences

### Unicode lexical + Unicode mood

```text
k″<′>‴ q⁗ = ⟦?+;⟧
```

Interpretation:

* lexical content
* question
* expecting yes
* confirmation-seeking

### ASCII lexical + ASCII mood

```text
k''<'>''' q'''' = [[?+;]]
```

### Numeric lexical + ASCII mood

```text
k2<1>3 q4 = [[?+;]]
```

---

### Suggestion

```text
k>″ <′ q ⟦!~⟧
```

ASCII:

```text
k>'' <' q [[!~]]
```

Numeric:

```text
k>2 <1 q [[!~]]
```

---

### Prohibition / “you must not”

```text
k⁗ > q<′ ⟦!-^⟧
```

ASCII:

```text
k'''' > q<' [[!-^]]
```

Numeric:

```text
k4 > q<1 [[!-^]]
```

---

### Rhetorical question with negative bias

```text
= q>‴ k″ ⟦?-:⟧
```

ASCII:

```text
= q>''' k'' [[?-:]]
```

Numeric:

```text
= q>3 k2 [[?-:]]
```

---

## 23. Recommended usage hierarchy

For practical use:

### Preferred literary / polished transliteration

* Unicode width symbols: `′ ″ ‴ ⁗`
* Unicode mood brackets: `⟦ ⟧`

### Plain-text / email / code-safe transliteration

* ASCII tick groups: `' '' ''' ''''`
* ASCII mood brackets: `[[ ]]`

### Pedagogical / dictionary / technical shorthand

* numeric width substitutes: `1 2 3 4`
* ASCII or Unicode mood brackets

---

## 24. Compact summary

### Lexical layer

```text
[onset?][contour?][width?]
```

* onset: `k q`
* contour: `< >`, parallel omitted
* width:

  * Unicode: `′ ″ ‴ ⁗`
  * ASCII: `' '' ''' ''''`
  * numeric alt: `1 2 3 4`
* if syllable would otherwise be empty: `=`

### Word layer

* spaces separate words
* no syllable separators

### Mood layer

```text
⟦ACT BIAS FORCE KNOW DISC⟧
```

or ASCII:

```text
[[ACT BIAS FORCE KNOW DISC]]
```

with symbols:

* ACT: `. ? ! ‼ / !!`
* BIAS: `+ - 0`
* FORCE: `~ ^`
* KNOW: `> " =`
* DISC: `: ; *`

---

## 25. One cleaned final recommendation

If you want the most practical standard form, I’d suggest this as the official “scholarly romanization”:

### Lexical

* `k q`
* `< >`
* `′ ″ ‴ ⁗`
* `=`
* spaces between words

### Mood

* `⟦ ⟧`
* `. ? ! ‼`
* `+ - 0`
* `~ ^`
* `> " =`
* `: ; *`

### Plain ASCII fallback

* `k q`
* `< >`
* `' '' ''' ''''` or `1 2 3 4`
* `=`
* `[[ ]]`
* `. ? ! !!`
* `+ - 0`
* `~ ^`
* `> " =`
* `: ; *`

---

## 26. Dialogue transcription convention

Dialogue may be written using **speaker prefixes**.

Format:

```text
SpeakerID: utterance
```

Example:

```text
S1: k″ q″ = <
S2: q<′ ?
```

Rules:

* speaker ID appears at start of line
* colon separates speaker label and utterance
* mood cluster appears at end of line if present

Example with mood:

```text
S1: q<′ k″ = ⟦.>⟧
S2: < k<′ ⟦?0⟧
```

This format is intended for **machine-parsable corpora and synthesis pipelines**.

---

## 27. Example narrative dialogue

Example simplified dialogue format:

```text
S1: k= < q<‴′ ⟦.">⟧
S2: < k<′ ⟦?0⟧
S1: <″ q″ = < ⟦.⟧
```

Gloss (conceptual):

```text
S1: I tell you a story told by another
S2: what happened?
S1: a hunter chased an animal
```

Such examples are useful for testing:

* parsing
* prosody mapping
* audio rendering
