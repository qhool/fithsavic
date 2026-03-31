from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Dict, Literal

from src.core.romanization import Dialogue, DialogueLine, MoodCluster, Word, parse_dialogue
from src.core.speech_models import (
    CharacteristicTune,
    ChunkMetadata,
    ClackEvent,
    ClackTimbre,
    ClackType,
    EqualScale,
    ExplicitSubtitleGroup,
    ExplicitTokenizedLine,
    ExpressionContext,
    NoteEvent,
    PitchBasis,
    RelativePitchRef,
    Score,
    ScoreChunk,
    ScoreGlobal,
    Speaker,
    SpeakerFileRef,
    SubtitleBlock,
    TokenSpan,
    TuneAnchorPoint,
    WidthClass,
    WhistleTimbre,
    load_speaker_definitions_file,
    width_class_semitones,
)
from src.progress import ProgressCallback, emit_progress
from src.speech.tune_variation import TuneVariationProfile, vary_tune


@dataclass
class ScoreGenerationOptions:
    tempo_bpm: float = 132.0
    ticks_per_beat: int = 480
    concert_a_hz: float = 440.0
    syllable_duration_ticks: int = 150
    word_gap_ticks: int = 12
    utterance_gap_ticks: int = 120
    line_gap_ticks: int = 80
    speaker_change_gap_ticks: int = 260
    whistle_offset_ticks: int = 8
    default_instrument: str = "flute"
    default_base_register_midi: int = 79
    speaker_output_mode: Literal["inline", "external_file"] = "inline"
    speaker_file_path: str | None = None
    source_dir: str | None = None


_DEFAULT_CHARACTERISTIC_TUNE = CharacteristicTune(
    class_="MARY",
    contour="level",
    terminal="low",
    range_="narrow",
    timing="aligned",
    anchor_points=[
        TuneAnchorPoint(pos=0.0, upper_midi=64),
        TuneAnchorPoint(pos=0.03199791883454735, upper_midi=64),
        TuneAnchorPoint(pos=0.03225806451612903, upper_midi=62),
        TuneAnchorPoint(pos=0.06425598335067638, upper_midi=62),
        TuneAnchorPoint(pos=0.06451612903225806, upper_midi=60),
        TuneAnchorPoint(pos=0.09651404786680541, upper_midi=60),
        TuneAnchorPoint(pos=0.0967741935483871, upper_midi=62),
        TuneAnchorPoint(pos=0.12877211238293443, upper_midi=62),
        TuneAnchorPoint(pos=0.12903225806451613, upper_midi=64),
        TuneAnchorPoint(pos=0.1610301768990635, upper_midi=64),
        TuneAnchorPoint(pos=0.16129032258064516, upper_midi=64),
        TuneAnchorPoint(pos=0.19328824141519252, upper_midi=64),
        TuneAnchorPoint(pos=0.1935483870967742, upper_midi=64),
        TuneAnchorPoint(pos=0.2578043704474506, upper_midi=64),
        TuneAnchorPoint(pos=0.25806451612903225, upper_midi=62),
        TuneAnchorPoint(pos=0.2900624349635796, upper_midi=62),
        TuneAnchorPoint(pos=0.2903225806451613, upper_midi=62),
        TuneAnchorPoint(pos=0.32232049947970864, upper_midi=62),
        TuneAnchorPoint(pos=0.3225806451612903, upper_midi=62),
        TuneAnchorPoint(pos=0.3868366285119667, upper_midi=62),
        TuneAnchorPoint(pos=0.3870967741935484, upper_midi=64),
        TuneAnchorPoint(pos=0.41909469302809577, upper_midi=64),
        TuneAnchorPoint(pos=0.41935483870967744, upper_midi=67),
        TuneAnchorPoint(pos=0.45135275754422477, upper_midi=67),
        TuneAnchorPoint(pos=0.45161290322580644, upper_midi=67),
        TuneAnchorPoint(pos=0.5158688865764829, upper_midi=67),
        TuneAnchorPoint(pos=0.5161290322580645, upper_midi=64),
        TuneAnchorPoint(pos=0.5481269510926119, upper_midi=64),
        TuneAnchorPoint(pos=0.5483870967741935, upper_midi=62),
        TuneAnchorPoint(pos=0.5803850156087409, upper_midi=62),
        TuneAnchorPoint(pos=0.5806451612903226, upper_midi=60),
        TuneAnchorPoint(pos=0.6126430801248699, upper_midi=60),
        TuneAnchorPoint(pos=0.6129032258064516, upper_midi=62),
        TuneAnchorPoint(pos=0.644901144640999, upper_midi=62),
        TuneAnchorPoint(pos=0.6451612903225806, upper_midi=64),
        TuneAnchorPoint(pos=0.677159209157128, upper_midi=64),
        TuneAnchorPoint(pos=0.6774193548387096, upper_midi=64),
        TuneAnchorPoint(pos=0.709417273673257, upper_midi=64),
        TuneAnchorPoint(pos=0.7096774193548387, upper_midi=64),
        TuneAnchorPoint(pos=0.741675338189386, upper_midi=64),
        TuneAnchorPoint(pos=0.7419354838709677, upper_midi=64),
        TuneAnchorPoint(pos=0.7739334027055151, upper_midi=64),
        TuneAnchorPoint(pos=0.7741935483870968, upper_midi=62),
        TuneAnchorPoint(pos=0.8061914672216441, upper_midi=62),
        TuneAnchorPoint(pos=0.8064516129032258, upper_midi=62),
        TuneAnchorPoint(pos=0.8384495317377731, upper_midi=62),
        TuneAnchorPoint(pos=0.8387096774193549, upper_midi=64),
        TuneAnchorPoint(pos=0.8707075962539021, upper_midi=64),
        TuneAnchorPoint(pos=0.8709677419354839, upper_midi=62),
        TuneAnchorPoint(pos=0.9029656607700313, upper_midi=62),
        TuneAnchorPoint(pos=0.9032258064516129, upper_midi=60),
        TuneAnchorPoint(pos=1.0, upper_midi=60),
    ],
    mood_cluster="[[.]]",
)


def _stable_seed(*parts: object) -> int:
    raw = "::".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "big")


def _cluster_to_bracketed(mood: MoodCluster | None) -> str:
    if not mood:
        return "⟦.⟧"
    raw = mood.raw
    style = mood.bracket_style
    if style == "ascii":
        return f"[[{raw}]]"
    return f"⟦{raw}⟧"


def _metadata_speaker_overrides(dialogue: Dialogue) -> dict[str, Any]:
    metadata = dialogue.metadata
    if metadata is None:
        return {}
    speakers = metadata.get("speakers")
    return speakers if isinstance(speakers, dict) else {}


def _load_speaker_override_file(
    speaker_id: str,
    path: str,
    *,
    source_dir: str | None = None,
) -> dict[str, Any]:
    loaded = load_speaker_definitions_file(path, base_dir=source_dir)
    if speaker_id in loaded:
        speaker = loaded[speaker_id]
        payload = speaker.model_dump(mode="json", by_alias=True)
        payload["id"] = speaker_id
        return payload

    if len(loaded) == 1:
        speaker = next(iter(loaded.values()))
        payload = speaker.model_dump(mode="json", by_alias=True)
        payload["id"] = speaker_id
        return payload

    raise ValueError(f"speaker definition file '{path}' must contain speaker '{speaker_id}'")


def _shift_tune(tune: CharacteristicTune, midi_shift: int) -> CharacteristicTune:
    return CharacteristicTune(
        class_=tune.class_,
        contour=tune.contour,
        terminal=tune.terminal,
        range_=tune.range_,
        timing=tune.timing,
        anchor_points=[
            TuneAnchorPoint(pos=point.pos, upper_midi=max(0, min(127, point.upper_midi + midi_shift)))
            for point in tune.anchor_points
        ],
        mood_cluster=tune.mood_cluster,
    )


def _base_characteristic_tune() -> CharacteristicTune:
    return CharacteristicTune(
        class_=_DEFAULT_CHARACTERISTIC_TUNE.class_,
        contour=_DEFAULT_CHARACTERISTIC_TUNE.contour,
        terminal=_DEFAULT_CHARACTERISTIC_TUNE.terminal,
        range_=_DEFAULT_CHARACTERISTIC_TUNE.range_,
        timing=_DEFAULT_CHARACTERISTIC_TUNE.timing,
        anchor_points=[
            TuneAnchorPoint(pos=point.pos, upper_midi=point.upper_midi)
            for point in _DEFAULT_CHARACTERISTIC_TUNE.anchor_points
        ],
        mood_cluster=_DEFAULT_CHARACTERISTIC_TUNE.mood_cluster,
    )


def _interpolate_tune_midi(tune: CharacteristicTune, rel_pos: float) -> int:
    if not tune.anchor_points:
        return 84
    if rel_pos <= tune.anchor_points[0].pos:
        return tune.anchor_points[0].upper_midi
    if rel_pos >= tune.anchor_points[-1].pos:
        return tune.anchor_points[-1].upper_midi

    for left, right in zip(tune.anchor_points, tune.anchor_points[1:]):
        if left.pos <= rel_pos <= right.pos:
            span = max(right.pos - left.pos, 1e-6)
            t = (rel_pos - left.pos) / span
            midi = left.upper_midi + (right.upper_midi - left.upper_midi) * t
            return int(round(midi))
    return tune.anchor_points[-1].upper_midi


def _default_characteristic_tune(
    speaker_id: str, channel: int, base_register_midi: int
) -> CharacteristicTune:
    base = _base_characteristic_tune()
    center = sum(point.upper_midi for point in base.anchor_points) / len(base.anchor_points)
    target_center = base_register_midi + 12
    shifted = _shift_tune(base, int(round(target_center - center)))
    profile = TuneVariationProfile(
        min_upper_midi=max(0, base_register_midi - 2),
        max_upper_midi=min(127, base_register_midi + 24),
        max_step_jump=4,
        max_anchor_shift=1,
        max_time_shift=0.03,
        range_scale_min=0.96,
        range_scale_max=1.04,
    )
    return vary_tune(shifted, profile, seed=_stable_seed(speaker_id, channel, "characteristic"))


def _speaker_from_override(
    speaker_id: str,
    override: Any,
    *,
    channel: int,
    instrument: str,
    base_register: int,
    source_dir: str | None = None,
) -> Speaker:
    if isinstance(override, str):
        return Speaker.create(
            id=speaker_id,
            name=override,
            channel=channel,
            instrument=instrument,
            base_register_midi=base_register,
        )

    if isinstance(override, dict):
        if "path" in override:
            path = override.get("path")
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"speaker override for '{speaker_id}' must provide a non-empty path")
            payload = _load_speaker_override_file(
                speaker_id,
                path,
                source_dir=source_dir,
            )
            payload.update({key: value for key, value in override.items() if key != "path"})
        else:
            payload = dict(override)
        payload.setdefault("id", speaker_id)
        payload.setdefault("channel", channel)
        payload.setdefault("instrument", instrument)
        payload.setdefault("base_register_midi", base_register)
        return Speaker.create(**payload)

    return Speaker.create(
        id=speaker_id,
        channel=channel,
        instrument=instrument,
        base_register_midi=base_register,
    )


def _build_speakers(dialogue: Dict[str, Any], options: ScoreGenerationOptions) -> dict[str, Speaker]:
    overrides = _metadata_speaker_overrides(dialogue)
    speakers: dict[str, Speaker] = {}
    for line in dialogue.lines:
        speaker_id = line.speaker
        if speaker_id in speakers:
            continue

        channel = len(speakers) + 1
        instrument = options.default_instrument
        base_register = options.default_base_register_midi + (channel - 1) * 2
        if speaker_id == "S1":
            instrument = "oboe"
            base_register = 60
        elif speaker_id == "S2":
            instrument = "flute"
            base_register = 76

        speaker = _speaker_from_override(
            speaker_id,
            overrides.get(speaker_id),
            channel=channel,
            instrument=instrument,
            base_register=base_register,
            source_dir=options.source_dir,
        )
        if speaker.characteristic_tune is None:
            speaker.characteristic_tune = _default_characteristic_tune(
                speaker_id,
                speaker.channel or channel,
                speaker.base_register_midi or base_register,
            )
        if speaker.whistle_timbre is None:
            speaker.whistle_timbre = WhistleTimbre()
        if speaker.clack_timbre is None:
            speaker.clack_timbre = ClackTimbre()
        if speaker.channel is None:
            speaker.channel = channel
        if speaker.instrument is None:
            speaker.instrument = instrument
        if speaker.base_register_midi is None:
            speaker.base_register_midi = base_register
        speakers[speaker_id] = speaker
    return speakers


def _mood_shifted_tune(
    base_tune: CharacteristicTune, mood: MoodCluster | None
) -> CharacteristicTune:
    points = [TuneAnchorPoint(pos=point.pos, upper_midi=point.upper_midi) for point in base_tune.anchor_points]
    act = mood.act if mood is not None else None
    raw = mood.raw if mood is not None else ""
    bias = mood.bias if mood is not None else None
    force = mood.force if mood is not None else None
    knowledge = mood.knowledge if mood is not None and mood.knowledge is not None else ""

    if act == "?":
        points[-1] = TuneAnchorPoint(pos=points[-1].pos, upper_midi=min(127, points[-1].upper_midi + 4))
    elif act in {"!", "evaluative"}:
        peak_index = max(range(len(points)), key=lambda idx: points[idx].upper_midi)
        points[peak_index] = TuneAnchorPoint(
            pos=points[peak_index].pos,
            upper_midi=min(127, points[peak_index].upper_midi + 4),
        )
        points[-1] = TuneAnchorPoint(pos=points[-1].pos, upper_midi=max(0, points[-1].upper_midi - 2))
    else:
        points[-1] = TuneAnchorPoint(pos=points[-1].pos, upper_midi=max(0, points[-1].upper_midi - 2))

    if force == "^":
        points = [
            TuneAnchorPoint(pos=point.pos, upper_midi=max(0, min(127, point.upper_midi + 2)))
            for point in points
        ]
    elif force == "~":
        center = sum(point.upper_midi for point in points) / len(points)
        points = [
            TuneAnchorPoint(
                pos=point.pos,
                upper_midi=int(round(center + (point.upper_midi - center) * 0.85)),
            )
            for point in points
        ]

    if ">" in knowledge and len(points) >= 3:
        points[-2] = TuneAnchorPoint(pos=points[-2].pos, upper_midi=min(127, points[-2].upper_midi + 2))
    if bias == "0":
        points[-1] = TuneAnchorPoint(pos=points[-1].pos, upper_midi=min(127, points[-1].upper_midi + 2))

    return CharacteristicTune(
        class_=raw or base_tune.class_,
        contour=base_tune.contour,
        terminal=base_tune.terminal,
        range_=base_tune.range_,
        timing=base_tune.timing,
        anchor_points=points,
        mood_cluster=_cluster_to_bracketed(mood),
    )


def _variation_profile_for_tune(
    tune: CharacteristicTune,
    mood: MoodCluster | None,
) -> TuneVariationProfile:
    mids = [point.upper_midi for point in tune.anchor_points]
    act = mood.act if mood is not None else None
    force = mood.force if mood is not None else None
    max_anchor_shift = 2 if act in {"?", "!", "evaluative"} else 1
    max_time_shift = 0.06 if act == "?" else 0.03
    range_scale_min = 0.95
    range_scale_max = 1.05
    if force == "^":
        range_scale_max = 1.12
    elif force == "~":
        range_scale_max = 1.0
        range_scale_min = 0.88

    return TuneVariationProfile(
        min_upper_midi=max(0, min(mids) - 6),
        max_upper_midi=min(127, max(mids) + 6),
        max_step_jump=5,
        max_anchor_shift=max_anchor_shift,
        max_time_shift=max_time_shift,
        range_scale_min=range_scale_min,
        range_scale_max=range_scale_max,
    )


def _realize_chunk_tune(
    speaker: Speaker,
    mood: MoodCluster | None,
    chunk_id: str,
) -> CharacteristicTune:
    if speaker.characteristic_tune is None:
        raise ValueError(f"speaker '{speaker.id}' does not define a characteristic tune")
    mood_tune = _mood_shifted_tune(speaker.characteristic_tune, mood)
    profile = _variation_profile_for_tune(mood_tune, mood)
    return vary_tune(
        mood_tune,
        profile,
        seed=_stable_seed(speaker.id, chunk_id, mood.raw if mood is not None else ""),
    )


def _contour_end_interval(
    contour: str,
    current_interval: int,
    previous_interval: int | None,
    next_interval: int | None,
) -> int:
    if contour == "parallel":
        return current_interval

    if contour == "converging":
        neighbor = next_interval if next_interval is not None else previous_interval
        if neighbor is None:
            return max(1, current_interval - max(1, current_interval // 2))
        diff = neighbor - current_interval
        step = max(1, abs(diff + 1) // 2)
        return max(1, current_interval + (_sign(diff) * step))

    neighbor = previous_interval if previous_interval is not None else next_interval
    if neighbor is None:
        return current_interval + max(1, current_interval // 2)
    diff = current_interval - neighbor
    direction = _sign(diff) if diff != 0 else 1
    step = max(1, abs(diff + 1) // 2)
    return max(1, current_interval + (direction * step))


def _sign(value: int) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _line_timing_overrides(
    dialogue: Dialogue, line: DialogueLine, options: ScoreGenerationOptions
) -> Dict[str, int]:
    defaults = {
        "syllable_duration_ticks": options.syllable_duration_ticks,
        "word_gap_ticks": options.word_gap_ticks,
        "line_gap_ticks": options.line_gap_ticks,
        "speaker_change_gap_ticks": options.speaker_change_gap_ticks,
        "whistle_offset_ticks": options.whistle_offset_ticks,
    }

    metadata = dialogue.metadata
    if metadata is None:
        return defaults

    timing_map = metadata.get("speech_timing")
    if not isinstance(timing_map, dict):
        return defaults

    def apply_profile(profile: dict[str, object], current: dict[str, int]) -> dict[str, int]:
        out = current.copy()
        for key in defaults:
            if key in profile:
                out[key] = int(profile[key])
        if "rate_scale" in profile:
            scale = float(profile["rate_scale"])
            if scale > 0:
                for key in defaults:
                    out[key] = max(1, int(round(out[key] * scale)))
        return out

    default_profile = timing_map.get("default")
    if default_profile is None:
        default_profile = timing_map.get("*")
    if isinstance(default_profile, dict):
        defaults = apply_profile(default_profile, defaults)

    direction = line.direction
    if not direction:
        return defaults

    profile = timing_map.get(direction)
    if profile is None:
        profile = timing_map.get(str(direction).lower())
    if not isinstance(profile, dict):
        return defaults

    return apply_profile(profile, defaults)


def _speaker_output(
    speakers: dict[str, Speaker],
    options: ScoreGenerationOptions,
) -> dict[str, Speaker] | SpeakerFileRef:
    if options.speaker_output_mode == "inline":
        return speakers
    if not options.speaker_file_path:
        raise ValueError("speaker_file_path is required when speaker_output_mode='external_file'")
    return SpeakerFileRef(path=options.speaker_file_path)


def _build_romanization_subtitles(
    words: list[Word],
    word_starts_s: list[float],
    chunk_duration_s: float,
) -> list[SubtitleBlock]:
    if not words:
        return []

    tokens = [word.raw for word in words]
    text = ""
    token_spans: list[TokenSpan] = []
    cursor = 0
    for index, token in enumerate(tokens):
        if index:
            text += " "
            cursor += 1
        start = cursor
        text += token
        cursor += len(token)
        token_spans.append(TokenSpan(start=start, end=cursor))

    return [
        SubtitleBlock(
            start=0.0,
            end=chunk_duration_s,
            blocks=[
                ExplicitSubtitleGroup(
                    name="romanization",
                    description="Romanized words",
                    lines=[
                        ExplicitTokenizedLine(
                            text=text,
                            token_spans=token_spans,
                            time_indices=word_starts_s,
                        )
                    ],
                )
            ],
        )
    ]


def generate_score_from_parsed_dialogue(
    dialogue: Dialogue | Dict[str, Any],
    options: ScoreGenerationOptions | None = None,
    *,
    progress_callback: ProgressCallback | None = None,
) -> Score:
    dialogue = Dialogue.from_data(dialogue)
    options = options or ScoreGenerationOptions()
    if options.source_dir is None and isinstance(dialogue.source_path, str):
        options = ScoreGenerationOptions(
            **{
                **options.__dict__,
                "source_dir": str(Path(dialogue.source_path).resolve().parent),
            }
        )
    speakers = _build_speakers(dialogue, options)
    sec_per_tick = 60.0 / (options.tempo_bpm * options.ticks_per_beat)
    total_lines = max(1, len(dialogue.lines))
    emit_progress(
        progress_callback,
        stage="score",
        percent=0.0,
        absolute=f"0/{total_lines} lines",
        detail="initializing",
    )

    chunks: list[ScoreChunk] = []
    start_tick = 0
    for idx, line in enumerate(dialogue.lines):
        utterance_ast = line.utterance
        words = utterance_ast.words
        timing = _line_timing_overrides(dialogue, line, options)
        syllable_duration_ticks = timing["syllable_duration_ticks"]
        word_gap_ticks = timing["word_gap_ticks"]
        whistle_offset_ticks = timing["whistle_offset_ticks"]

        speaker = speakers[line.speaker]
        realized_tune = _realize_chunk_tune(speaker, utterance_ast.mood, f"u{idx + 1}")

        total_syllables = sum(len(word.syllables) for word in words)
        duration_ticks = total_syllables * syllable_duration_ticks
        if words:
            duration_ticks += (len(words) - 1) * word_gap_ticks

        upper_notes: list[NoteEvent] = []
        lower_notes: list[NoteEvent] = []
        clacks: list[ClackEvent] = []
        interval_stream = [
            width_class_semitones(WidthClass(int(syllable.width_level)))
            for word in words
            for syllable in word.syllables
        ]
        word_starts_s: list[float] = []

        cursor = 0
        syllable_index = 0
        base_register = speaker.base_register_midi or options.default_base_register_midi
        for word_index, word in enumerate(words):
            word_starts_s.append(cursor * sec_per_tick)
            for syllable in word.syllables:
                midpoint = cursor + (syllable_duration_ticks / 2)
                rel_pos = midpoint / max(duration_ticks, 1)
                upper_midi = _interpolate_tune_midi(realized_tune, rel_pos)
                upper_degree = upper_midi - base_register
                interval = interval_stream[syllable_index]
                previous_interval = interval_stream[syllable_index - 1] if syllable_index > 0 else None
                next_interval = (
                    interval_stream[syllable_index + 1]
                    if syllable_index < len(interval_stream) - 1
                    else None
                )
                end_interval = _contour_end_interval(
                    str(syllable.contour),
                    interval,
                    previous_interval,
                    next_interval,
                )

                note_start_ticks = cursor + (0 if syllable.onset == "none" else whistle_offset_ticks)
                note_duration_ticks = max(1, syllable_duration_ticks - (note_start_ticks - cursor))
                note_start_s = note_start_ticks * sec_per_tick
                note_duration_s = note_duration_ticks * sec_per_tick

                upper_notes.append(
                    NoteEvent(
                        start=note_start_s,
                        duration=note_duration_s,
                        pitch=RelativePitchRef(
                            degree=upper_degree,
                            basis=PitchBasis.NEUTRAL_UPPER,
                        ),
                    )
                )

                lower_start_degree = upper_degree - interval
                lower_end_degree = upper_degree - end_interval
                if syllable.contour == "parallel":
                    lower_notes.append(
                        NoteEvent(
                            start=note_start_s,
                            duration=note_duration_s,
                            pitch=RelativePitchRef(
                                degree=lower_start_degree,
                                basis=PitchBasis.NEUTRAL_LOWER,
                            ),
                        )
                    )
                else:
                    first_ticks = max(1, note_duration_ticks // 2)
                    second_ticks = max(1, note_duration_ticks - first_ticks)
                    lower_notes.append(
                        NoteEvent(
                            start=note_start_s,
                            duration=first_ticks * sec_per_tick,
                            pitch=RelativePitchRef(
                                degree=lower_start_degree,
                                basis=PitchBasis.NEUTRAL_LOWER,
                            ),
                        )
                    )
                    lower_notes.append(
                        NoteEvent(
                            start=(note_start_ticks + first_ticks) * sec_per_tick,
                            duration=second_ticks * sec_per_tick,
                            pitch=RelativePitchRef(
                                degree=lower_end_degree,
                                basis=PitchBasis.NEUTRAL_LOWER,
                            ),
                        )
                    )

                onset = str(syllable.onset)
                if onset == "soft":
                    clacks.append(ClackEvent(start=cursor * sec_per_tick, clack_type=ClackType.SOFT))
                elif onset == "hard":
                    clacks.append(ClackEvent(start=cursor * sec_per_tick, clack_type=ClackType.HARD))

                cursor += syllable_duration_ticks
                syllable_index += 1

            if word_index < len(words) - 1:
                cursor += word_gap_ticks

        chunk_duration_s = (cursor * sec_per_tick) + 1e-9
        chunks.append(
            ScoreChunk(
                id=f"u{idx + 1}",
                speaker=line.speaker,
                start=start_tick * sec_per_tick,
                duration=chunk_duration_s,
                metadata=ChunkMetadata(),
                upper_notes=upper_notes,
                lower_notes=lower_notes,
                clacks=clacks,
                expression=[],
                subtitles=_build_romanization_subtitles(words, word_starts_s, chunk_duration_s),
                provenance=None,
            )
        )
        emit_progress(
            progress_callback,
            stage="score",
            percent=(100.0 * (idx + 1) / total_lines),
            absolute=f"{idx + 1}/{total_lines} lines",
            detail=f"{line.speaker} u{idx + 1}",
        )

        if idx < len(dialogue.lines) - 1:
            next_speaker = dialogue.lines[idx + 1].speaker
            gap_ticks = (
                timing["speaker_change_gap_ticks"]
                if next_speaker != line.speaker
                else timing["line_gap_ticks"]
            )
        else:
            gap_ticks = 0
        start_tick += duration_ticks + gap_ticks

    score = Score(
        global_=ScoreGlobal(
            scale=EqualScale(
                kind="equal",
                divisions=12,
                names=["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"],
            )
        ),
        expression_context=ExpressionContext(),
        speakers=_speaker_output(speakers, options),
        chunks=chunks,
    )
    emit_progress(
        progress_callback,
        stage="score",
        percent=100.0,
        absolute=f"{total_lines}/{total_lines} lines",
        detail=f"{len(chunks)} chunks",
    )
    return score


def generate_score_from_dialogue_text(
    text: str, options: ScoreGenerationOptions | None = None
) -> Score:
    return generate_score_from_parsed_dialogue(parse_dialogue(text), options=options)
