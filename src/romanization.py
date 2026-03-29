from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from src.schemas.romanization import (
    DialogueData,
    DialogueLineData,
    MoodClusterData,
    RomanizedTextData,
    SyllableData,
    WordData,
)

try:
    import yaml
except ModuleNotFoundError:  # pragma: no cover - exercised when optional dep is missing
    yaml = None


WIDTH_NAME_BY_LEVEL = {
    0: "narrow",
    1: "small",
    2: "medium",
    3: "wide",
    4: "very_wide",
}

UNICODE_WIDTH_MAP = {
    "′": 1,
    "″": 2,
    "‴": 3,
    "⁗": 4,
}

ACT_SYMBOLS = {".", "?", "!", "‼", "!!"}
BIAS_SYMBOLS = {"+", "-", "0"}
FORCE_SYMBOLS = {"~", "^"}
KNOWLEDGE_SYMBOLS = {">", '"', "="}
DISCOURSE_SYMBOLS = {":", ";", "*"}
SPEAKER_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
SPEAKER_LINE_RE = re.compile(
    r"^(?P<speaker>[A-Za-z][A-Za-z0-9_-]*)(?:\s*\((?P<direction>[^)]+)\))?\s*:\s*(?P<utterance>.+)$"
)


class _SchemaBackedModel:
    def to_schema(self):
        raise NotImplementedError

    def to_dict(self) -> dict[str, object]:
        return self.to_schema().model_dump(mode="json", by_alias=True)

    def __getitem__(self, key: str):
        return self.to_dict()[key]

    def get(self, key: str, default=None):
        return self.to_dict().get(key, default)


@dataclass(frozen=True)
class Syllable(_SchemaBackedModel):
    raw: str
    onset: str
    contour: str
    width_level: int
    explicit_parallel: bool = False

    @property
    def width(self) -> str:
        return WIDTH_NAME_BY_LEVEL[self.width_level]

    @classmethod
    def from_schema(cls, syllable: SyllableData) -> "Syllable":
        return cls(
            raw=syllable.raw,
            onset=syllable.onset,
            contour=syllable.contour,
            width_level=syllable.width_level,
            explicit_parallel=syllable.explicit_parallel,
        )

    def to_schema(self) -> SyllableData:
        return SyllableData(
            raw=self.raw,
            onset=self.onset,
            contour=self.contour,
            width_level=self.width_level,
            width=self.width,
            explicit_parallel=self.explicit_parallel,
        )

    def to_text(self) -> str:
        return self.raw


@dataclass(frozen=True)
class Word(_SchemaBackedModel):
    raw: str
    syllables: list[Syllable]

    @classmethod
    def from_schema(cls, word: WordData) -> "Word":
        return cls(
            raw=word.raw,
            syllables=[Syllable.from_schema(syllable) for syllable in word.syllables],
        )

    def to_schema(self) -> WordData:
        return WordData(
            raw=self.raw,
            syllables=[syllable.to_schema() for syllable in self.syllables],
        )

    def to_text(self) -> str:
        return self.raw


@dataclass(frozen=True)
class MoodCluster(_SchemaBackedModel):
    raw: str
    bracket_style: str = "unicode"
    act: str | None = None
    bias: str | None = None
    force: str | None = None
    knowledge: str | None = None
    discourse: str | None = None

    @classmethod
    def from_schema(cls, mood: MoodClusterData) -> "MoodCluster":
        return cls(
            raw=mood.raw,
            bracket_style=mood.bracket_style,
            act=mood.act,
            bias=mood.bias,
            force=mood.force,
            knowledge=mood.knowledge,
            discourse=mood.discourse,
        )

    def to_schema(self) -> MoodClusterData:
        return MoodClusterData(
            raw=self.raw,
            bracket_style=self.bracket_style,
            act=self.act,
            bias=self.bias,
            force=self.force,
            knowledge=self.knowledge,
            discourse=self.discourse,
        )

    def to_text(self) -> str:
        if self.bracket_style == "ascii":
            return f"[[{self.raw}]]"
        return f"⟦{self.raw}⟧"


@dataclass(frozen=True)
class RomanizedText(_SchemaBackedModel):
    words: list[Word]
    mood: MoodCluster | None = None

    @classmethod
    def from_schema(cls, text: RomanizedTextData) -> "RomanizedText":
        return cls(
            words=[Word.from_schema(word) for word in text.words],
            mood=MoodCluster.from_schema(text.mood) if text.mood is not None else None,
        )

    @classmethod
    def from_data(cls, data: object) -> "RomanizedText":
        if isinstance(data, RomanizedText):
            return data
        return cls.from_schema(RomanizedTextData.model_validate(data))

    def to_schema(self) -> RomanizedTextData:
        return RomanizedTextData(
            words=[word.to_schema() for word in self.words],
            mood=self.mood.to_schema() if self.mood is not None else None,
        )

    def to_text(self) -> str:
        tokens = [word.to_text() for word in self.words]
        if self.mood is not None:
            tokens.append(self.mood.to_text())
        return " ".join(tokens)


@dataclass(frozen=True)
class DialogueLine(_SchemaBackedModel):
    raw: str
    speaker: str
    direction: str | None
    utterance: RomanizedText

    @classmethod
    def from_schema(cls, line: DialogueLineData) -> "DialogueLine":
        return cls(
            raw=line.raw,
            speaker=line.speaker,
            direction=line.direction,
            utterance=RomanizedText.from_schema(line.utterance),
        )

    def to_schema(self) -> DialogueLineData:
        return DialogueLineData(
            raw=self.raw,
            speaker=self.speaker,
            direction=self.direction,
            utterance=self.utterance.to_schema(),
        )

    def to_text(self) -> str:
        prefix = self.speaker
        if self.direction:
            prefix += f" ({self.direction})"
        return f"{prefix}: {self.utterance.to_text()}"


@dataclass(frozen=True)
class Dialogue(_SchemaBackedModel):
    metadata: dict[str, Any] | None
    lines: list[DialogueLine]
    source_path: str | None = None

    @classmethod
    def from_schema(cls, dialogue: DialogueData) -> "Dialogue":
        return cls(
            metadata=None if dialogue.metadata is None else dict(dialogue.metadata),
            lines=[DialogueLine.from_schema(line) for line in dialogue.lines],
            source_path=dialogue.source_path,
        )

    @classmethod
    def from_data(cls, data: object) -> "Dialogue":
        if isinstance(data, Dialogue):
            return data
        return cls.from_schema(DialogueData.model_validate(data))

    def to_schema(self) -> DialogueData:
        return DialogueData(
            metadata=None if self.metadata is None else dict(self.metadata),
            lines=[line.to_schema() for line in self.lines],
            source_path=self.source_path,
        )

    def to_text(self) -> str:
        lines = "\n".join(line.to_text() for line in self.lines)
        if self.metadata is None:
            return lines
        if yaml is None:
            raise ValueError("YAML front matter requires PyYAML. Install dependency 'pyyaml'.")
        front_matter = yaml.safe_dump(self.metadata, sort_keys=False).rstrip()
        if not lines:
            return f"---\n{front_matter}\n---"
        return f"---\n{front_matter}\n---\n{lines}"


def _normalize_input(text: str) -> str:
    return text.replace("’", "'")


def _strip_comment(line: str) -> str:
    hash_index = line.find("#")
    slash_index = line.find("//")

    cut_indices = [idx for idx in (hash_index, slash_index) if idx >= 0]
    if not cut_indices:
        return line
    return line[: min(cut_indices)].rstrip()


def _extract_yaml_front_matter(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    normalized = _normalize_input(text)
    if not normalized.startswith("---"):
        return None, normalized

    lines = normalized.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, normalized

    end_index: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_index = idx
            break

    if end_index is None:
        raise ValueError("Unterminated YAML front matter block")

    front_matter_text = "\n".join(lines[1:end_index])
    body_text = "\n".join(lines[end_index + 1 :])

    if yaml is None:
        raise ValueError("YAML front matter requires PyYAML. Install dependency 'pyyaml'.")

    parsed = yaml.safe_load(front_matter_text) if front_matter_text.strip() else {}
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError("YAML front matter must be a mapping/object at the top level")

    return parsed, body_text


def _parse_width(word: str, index: int) -> Tuple[Optional[int], int]:
    if index >= len(word):
        return None, 0

    symbol = word[index]
    if symbol in UNICODE_WIDTH_MAP:
        return UNICODE_WIDTH_MAP[symbol], 1

    if symbol == "'":
        count = 0
        while index + count < len(word) and word[index + count] == "'" and count < 4:
            count += 1
        if count > 0:
            return count, count

    if symbol.isdigit() and symbol in {"0", "1", "2", "3", "4"}:
        return int(symbol), 1

    return None, 0


def parse_romanized_word(word: str) -> Word:
    normalized = _normalize_input(word.strip())
    if not normalized:
        raise ValueError("Cannot parse empty word")

    syllables: List[Syllable] = []
    i = 0
    while i < len(normalized):
        symbol = normalized[i]

        if symbol == "=":
            syllables.append(
                Syllable(
                    raw="=",
                    onset="none",
                    contour="parallel",
                    width_level=0,
                    explicit_parallel=True,
                )
            )
            i += 1
            continue

        start = i
        onset = "none"
        if normalized[i] == "k":
            onset = "hard"
            i += 1
        elif normalized[i] == "q":
            onset = "soft"
            i += 1

        contour = "parallel"
        if i < len(normalized) and normalized[i] in {"<", ">"}:
            contour = "converging" if normalized[i] == "<" else "diverging"
            i += 1

        width_level = 0
        width_value, consumed = _parse_width(normalized, i)
        if width_value is not None:
            width_level = width_value
            i += consumed

        if i == start:
            raise ValueError(f"Unrecognized symbol in word '{word}' at index {i}: '{normalized[i]}'")

        syllables.append(
            Syllable(
                raw=normalized[start:i],
                onset=onset,
                contour=contour,
                width_level=width_level,
            )
        )

    return Word(raw=normalized, syllables=syllables)


def _extract_mood_token(tokens: List[str]) -> Tuple[List[str], Optional[str], Optional[str]]:
    if not tokens:
        return [], None, None

    last = tokens[-1]
    if last.startswith("⟦") and last.endswith("⟧"):
        return tokens[:-1], "unicode", last[1:-1]
    if last.startswith("[[") and last.endswith("]]"):
        return tokens[:-1], "ascii", last[2:-2]
    return tokens, None, None


def parse_mood_cluster(inner: str, bracket_style: str = "unicode") -> MoodCluster:
    i = 0
    act = None
    bias = None
    force = None
    knowledge_parts: List[str] = []
    discourse = None

    while i < len(inner):
        remaining = inner[i:]
        if remaining.startswith("!!"):
            symbol = "!!"
            i += 2
        else:
            symbol = inner[i]
            i += 1

        if symbol in ACT_SYMBOLS and act is None:
            act = "evaluative" if symbol in {"‼", "!!"} else symbol
            continue
        if symbol in BIAS_SYMBOLS and bias is None:
            bias = symbol
            continue
        if symbol in FORCE_SYMBOLS and force is None:
            force = symbol
            continue
        if symbol in KNOWLEDGE_SYMBOLS:
            if symbol in knowledge_parts:
                raise ValueError(f"Invalid or duplicate mood symbol: '{symbol}' in cluster '{inner}'")
            knowledge_parts.append(symbol)
            continue
        if symbol in DISCOURSE_SYMBOLS and discourse is None:
            discourse = symbol
            continue
        raise ValueError(f"Invalid or duplicate mood symbol: '{symbol}' in cluster '{inner}'")

    return MoodCluster(
        raw=inner,
        bracket_style=bracket_style,
        act=act,
        bias=bias,
        force=force,
        knowledge="".join(knowledge_parts) if knowledge_parts else None,
        discourse=discourse,
    )


def parse_romanization(text: str) -> RomanizedText:
    normalized = _normalize_input(text.strip())
    if not normalized:
        return RomanizedText(words=[], mood=None)

    tokens = [token for token in normalized.split() if token]
    word_tokens, bracket_style, mood_inner = _extract_mood_token(tokens)
    words = [parse_romanized_word(token) for token in word_tokens]
    mood = parse_mood_cluster(mood_inner, bracket_style) if mood_inner is not None else None

    return RomanizedText(words=words, mood=mood)


def parse_dialogue_line(line: str) -> DialogueLine:
    normalized = _strip_comment(_normalize_input(line)).strip()
    if not normalized:
        raise ValueError("Cannot parse empty dialogue line")
    match = SPEAKER_LINE_RE.match(normalized)
    if not match:
        raise ValueError("Dialogue line must match 'SPEAKER: utterance' or 'SPEAKER (direction): utterance'")

    speaker = match.group("speaker").strip()
    direction = (match.group("direction") or "").strip() or None
    utterance = match.group("utterance").strip()

    if not speaker:
        raise ValueError("Dialogue line speaker ID is empty")
    if not SPEAKER_ID_RE.match(speaker):
        raise ValueError(f"Invalid speaker ID: '{speaker}'")
    if not utterance:
        raise ValueError("Dialogue line utterance is empty")

    return DialogueLine(
        raw=normalized,
        speaker=speaker,
        direction=direction,
        utterance=parse_romanization(utterance),
    )


def parse_dialogue(text: str, *, source_path: str | Path | None = None) -> Dialogue:
    metadata, body = _extract_yaml_front_matter(text)
    lines = []
    for raw_line in _normalize_input(body).splitlines():
        cleaned = _strip_comment(raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    parsed = [parse_dialogue_line(line) for line in lines]
    return Dialogue(
        metadata=metadata,
        lines=parsed,
        source_path=str(Path(source_path)) if source_path is not None else None,
    )
