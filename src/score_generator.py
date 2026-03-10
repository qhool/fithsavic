from dataclasses import dataclass
from typing import Any, Dict, List

from src.romanization_parser import parse_dialogue
from src.score_format import (
    ClackTimbre,
    FitherScore,
    GlobalParams,
    OnsetType,
    Speaker,
    Syllable,
    SyllableContour,
    Tune,
    Utterance,
    WhistleTimbre,
    Word,
    WidthClass,
)


@dataclass
class ScoreGenerationOptions:
    # Tuned for faster, conversation-like information rate.
    tempo_bpm: float = 132.0
    ticks_per_beat: int = 480
    concert_a_hz: float = 440.0
    syllable_duration_ticks: int = 150
    word_gap_ticks: int = 12
    # Kept for backward compatibility. Prefer line_gap_ticks/speaker_change_gap_ticks.
    utterance_gap_ticks: int = 120
    line_gap_ticks: int = 80
    speaker_change_gap_ticks: int = 260
    whistle_offset_ticks: int = 8
    default_instrument: str = "flute"
    default_base_register_midi: int = 79


def _build_speakers(dialogue: Dict[str, Any], options: ScoreGenerationOptions) -> Dict[str, Speaker]:
    speakers: Dict[str, Speaker] = {}
    for line in dialogue.get("lines", []):
        speaker_id = line["speaker"]
        if speaker_id in speakers:
            continue
        channel = len(speakers) + 1
        instrument = options.default_instrument
        base_register = options.default_base_register_midi + (channel - 1) * 2

        # Dialogue defaults that keep S1 clearly lower and timbrally distinct.
        if speaker_id == "S1":
            instrument = "oboe"
            base_register = 60
        elif speaker_id == "S2":
            instrument = "flute"
            base_register = 76

        speakers[speaker_id] = Speaker(
            id=speaker_id,
            channel=channel,
            instrument=instrument,
            base_register_midi=base_register,
            whistle_timbre=WhistleTimbre(),
            clack_timbre=ClackTimbre(),
        )
    return speakers


def _cluster_to_bracketed(mood: Dict[str, Any] | None) -> str:
    if not mood:
        return "⟦.⟧"
    raw = mood.get("raw", "")
    style = mood.get("bracketStyle", "unicode")
    if style == "ascii":
        return f"[[{raw}]]"
    return f"⟦{raw}⟧"


def _mood_label(mood: Dict[str, Any] | None) -> str:
    if not mood:
        return "unspecified"
    raw = mood.get("raw", "")
    mapping = {
        ".": "statement",
        ".0": "continuation",
        ".^": "assertion_emphatic",
        ".>": "statement_reported",
        "?0": "question",
        ".~": "statement_uncertain",
        "!": "directive",
        ".^*": "statement_emphatic_surprised",
        ".:": "statement_contrast",
        ".^:": "statement_correction",
        "?*": "question_surprised",
        ".~>": "speculation",
    }
    if raw in mapping:
        return mapping[raw]
    return f"mood_{raw}" if raw else "unspecified"


def _tune_from_mood(mood: Dict[str, Any] | None) -> Tune:
    raw = (mood or {}).get("raw")
    tune_map = {
        ".": ("T1", "level", "low", "narrow", "aligned"),
        ".0": ("T2", "level", "high", "narrow", "aligned"),
        ".^": ("T3", "fall", "low", "wide", "aligned"),
        ".>": ("T4", "fall", "high", "wide", "delayed_fall"),
        "?0": ("T5", "rise", "high", "narrow", "aligned"),
        ".~": ("T6", "rise", "low", "narrow", "softened"),
        "!": ("T7", "rise-fall", "low", "wide", "aligned"),
        ".^*": ("T8", "rise-fall", "high", "wide", "aligned"),
        ".:": ("T9", "fall-rise", "high", "narrow", "aligned"),
        ".^:": ("T10", "fall-rise", "low", "wide", "aligned"),
        "?*": ("T11", "double-rise", "high", "wide", "aligned"),
        ".~>": ("T12", "double-rise", "low", "narrow", "delayed_fall"),
    }
    if raw in tune_map:
        cls, contour, terminal, range_name, timing = tune_map[raw]
    else:
        act = (mood or {}).get("act")
        if act == "?":
            cls, contour, terminal, range_name, timing = ("T5", "rise", "high", "narrow", "aligned")
        elif act == "!":
            cls, contour, terminal, range_name, timing = ("T7", "rise-fall", "low", "wide", "aligned")
        elif act == "evaluative":
            cls, contour, terminal, range_name, timing = ("T8", "rise-fall", "high", "wide", "aligned")
        else:
            cls, contour, terminal, range_name, timing = ("T1", "level", "low", "narrow", "aligned")

    if contour == "fall":
        points = [{"pos": 0.0, "upper_midi": 88}, {"pos": 1.0, "upper_midi": 82}]
    elif contour == "rise":
        points = [{"pos": 0.0, "upper_midi": 80}, {"pos": 1.0, "upper_midi": 88}]
    elif contour == "rise-fall":
        points = [{"pos": 0.0, "upper_midi": 82}, {"pos": 0.45, "upper_midi": 90}, {"pos": 1.0, "upper_midi": 83}]
    elif contour == "fall-rise":
        points = [{"pos": 0.0, "upper_midi": 88}, {"pos": 0.45, "upper_midi": 80}, {"pos": 1.0, "upper_midi": 86}]
    elif contour == "double-rise":
        points = [{"pos": 0.0, "upper_midi": 80}, {"pos": 0.5, "upper_midi": 85}, {"pos": 1.0, "upper_midi": 90}]
    else:
        points = [{"pos": 0.0, "upper_midi": 84}, {"pos": 1.0, "upper_midi": 84}]

    return Tune.from_dict(
        {
            "class": cls,
            "contour": contour,
            "terminal": terminal,
            "range": range_name,
            "timing": timing,
            "anchor_points": points,
            "mood_cluster": _cluster_to_bracketed(mood),
        }
    )


def _utterance_text(utterance_ast: Dict[str, Any]) -> str:
    words = [word["raw"] for word in utterance_ast.get("words", [])]
    mood = utterance_ast.get("mood")
    if mood:
        words.append(_cluster_to_bracketed(mood))
    return " ".join(words)


def _word_to_score_word(word_ast: Dict[str, Any], options: ScoreGenerationOptions) -> Word:
    return _word_to_score_word_with_timing(
        word_ast,
        syllable_duration_ticks=options.syllable_duration_ticks,
        whistle_offset_ticks=options.whistle_offset_ticks,
    )


def _word_to_score_word_with_timing(
    word_ast: Dict[str, Any], *, syllable_duration_ticks: int, whistle_offset_ticks: int
) -> Word:
    syllables: List[Syllable] = []
    for syllable_ast in word_ast.get("syllables", []):
        onset = OnsetType(syllable_ast["onset"])
        contour = SyllableContour(syllable_ast["contour"])
        width = WidthClass(int(syllable_ast["widthLevel"]))
        whistle_offset = whistle_offset_ticks
        clack_offset = 0
        if onset == OnsetType.NONE:
            whistle_offset = 0
        syllables.append(
            Syllable(
                onset=onset,
                contour=contour,
                width=width,
                duration_ticks=syllable_duration_ticks,
                clack_offset_ticks=clack_offset,
                whistle_offset_ticks=whistle_offset,
            )
        )
    return Word(romanized=word_ast["raw"], syllables=syllables)


def _line_timing_overrides(
    dialogue: Dict[str, Any], line: Dict[str, Any], options: ScoreGenerationOptions
) -> Dict[str, int]:
    defaults = {
        "syllable_duration_ticks": options.syllable_duration_ticks,
        "word_gap_ticks": options.word_gap_ticks,
        "line_gap_ticks": options.line_gap_ticks,
        "speaker_change_gap_ticks": options.speaker_change_gap_ticks,
        "whistle_offset_ticks": options.whistle_offset_ticks,
    }

    metadata = dialogue.get("metadata")
    if not isinstance(metadata, dict):
        return defaults

    timing_map = metadata.get("speech_timing")
    if not isinstance(timing_map, dict):
        return defaults

    direction = line.get("direction")
    if not direction:
        return defaults

    profile = timing_map.get(direction)
    if profile is None:
        profile = timing_map.get(str(direction).lower())
    if not isinstance(profile, dict):
        return defaults

    out = defaults.copy()
    for key in defaults.keys():
        if key in profile:
            out[key] = int(profile[key])
    if "rate_scale" in profile:
        scale = float(profile["rate_scale"])
        if scale > 0:
            for key in defaults.keys():
                out[key] = max(1, int(round(out[key] * scale)))
    return out


def generate_score_from_parsed_dialogue(
    dialogue: Dict[str, Any], options: ScoreGenerationOptions | None = None
) -> FitherScore:
    options = options or ScoreGenerationOptions()
    speakers = _build_speakers(dialogue, options)

    utterances: List[Utterance] = []
    start_tick = 0
    for idx, line in enumerate(dialogue.get("lines", [])):
        utterance_ast = line["utterance"]
        timing = _line_timing_overrides(dialogue, line, options)
        words = [
            _word_to_score_word_with_timing(
                word,
                syllable_duration_ticks=timing["syllable_duration_ticks"],
                whistle_offset_ticks=timing["whistle_offset_ticks"],
            )
            for word in utterance_ast.get("words", [])
        ]

        syllable_count = sum(len(word.syllables) for word in words)
        duration_ticks = syllable_count * timing["syllable_duration_ticks"]
        if words:
            duration_ticks += (len(words) - 1) * timing["word_gap_ticks"]

        utterances.append(
            Utterance(
                id=f"u{idx + 1}",
                speaker=line["speaker"],
                start_tick=start_tick,
                text=_utterance_text(utterance_ast),
                mood=_mood_label(utterance_ast.get("mood")),
                tune=_tune_from_mood(utterance_ast.get("mood")),
                words=words,
                duration_ticks=duration_ticks,
            )
        )
        if idx < len(dialogue.get("lines", [])) - 1:
            next_speaker = dialogue["lines"][idx + 1]["speaker"]
            if next_speaker != line["speaker"]:
                gap_ticks = timing["speaker_change_gap_ticks"]
            else:
                gap_ticks = timing["line_gap_ticks"]
        else:
            gap_ticks = 0
        start_tick += duration_ticks + gap_ticks

    return FitherScore(
        global_params=GlobalParams(
            tempo_bpm=options.tempo_bpm,
            ticks_per_beat=options.ticks_per_beat,
            concert_a_hz=options.concert_a_hz,
        ),
        speakers=speakers,
        utterances=utterances,
    )


def generate_score_from_dialogue_text(
    text: str, options: ScoreGenerationOptions | None = None
) -> FitherScore:
    return generate_score_from_parsed_dialogue(parse_dialogue(text), options=options)
