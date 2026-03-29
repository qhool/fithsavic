from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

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


def _normalize_input(text: str) -> str:
    # Accept curly apostrophe variant in ASCII mode.
    return text.replace("’", "'")


def _strip_comment(line: str) -> str:
    """
    Removes trailing comments from dialogue lines.
    Supported comment prefixes:
    - '#'
    - '//'
    """
    hash_index = line.find("#")
    slash_index = line.find("//")

    cut_indices = [idx for idx in (hash_index, slash_index) if idx >= 0]
    if not cut_indices:
        return line
    return line[: min(cut_indices)].rstrip()


def _extract_yaml_front_matter(text: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """
    Extract optional YAML front matter.

    Format:
    ---
    key: value
    ---
    dialogue lines...
    """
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


def parse_romanized_word(word: str) -> Dict[str, Any]:
    normalized = _normalize_input(word.strip())
    if not normalized:
        raise ValueError("Cannot parse empty word")

    syllables: List[Dict[str, Any]] = []
    i = 0
    while i < len(normalized):
        symbol = normalized[i]

        if symbol == "=":
            syllables.append(
                {
                    "type": "syllable",
                    "raw": "=",
                    "onset": "none",
                    "contour": "parallel",
                    "widthLevel": 0,
                    "width": WIDTH_NAME_BY_LEVEL[0],
                    "explicitParallel": True,
                }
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
            {
                "type": "syllable",
                "raw": normalized[start:i],
                "onset": onset,
                "contour": contour,
                "widthLevel": width_level,
                "width": WIDTH_NAME_BY_LEVEL[width_level],
                "explicitParallel": False,
            }
        )

    return {"type": "word", "raw": normalized, "syllables": syllables}


def _extract_mood_token(tokens: List[str]) -> Tuple[List[str], Optional[str], Optional[str]]:
    if not tokens:
        return [], None, None

    last = tokens[-1]
    if last.startswith("⟦") and last.endswith("⟧"):
        return tokens[:-1], "unicode", last[1:-1]
    if last.startswith("[[") and last.endswith("]]"):
        return tokens[:-1], "ascii", last[2:-2]
    return tokens, None, None


def parse_mood_cluster(inner: str, bracket_style: str = "unicode") -> Dict[str, Any]:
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

    return {
        "type": "moodCluster",
        "raw": inner,
        "bracketStyle": bracket_style,
        "act": act,
        "bias": bias,
        "force": force,
        "knowledge": "".join(knowledge_parts) if knowledge_parts else None,
        "discourse": discourse,
    }


def parse_romanization(text: str) -> Dict[str, Any]:
    normalized = _normalize_input(text.strip())
    if not normalized:
        return {"type": "romanizedText", "words": [], "mood": None}

    tokens = [token for token in normalized.split() if token]
    word_tokens, bracket_style, mood_inner = _extract_mood_token(tokens)
    words = [parse_romanized_word(token) for token in word_tokens]
    mood = parse_mood_cluster(mood_inner, bracket_style) if mood_inner is not None else None

    return {"type": "romanizedText", "words": words, "mood": mood}


def parse_dialogue_line(line: str) -> Dict[str, Any]:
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

    return {
        "type": "dialogueLine",
        "raw": normalized,
        "speaker": speaker,
        "direction": direction,
        "utterance": parse_romanization(utterance),
    }


def parse_dialogue(text: str, *, source_path: str | Path | None = None) -> Dict[str, Any]:
    metadata, body = _extract_yaml_front_matter(text)
    lines = []
    for raw_line in _normalize_input(body).splitlines():
        cleaned = _strip_comment(raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    parsed = [parse_dialogue_line(line) for line in lines]
    return {
        "type": "dialogue",
        "metadata": metadata,
        "lines": parsed,
        "source_path": str(Path(source_path)) if source_path is not None else None,
    }
