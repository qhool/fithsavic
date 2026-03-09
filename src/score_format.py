import json
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional


FORMAT_NAME = "fither-score-v1"


class ScoreValidationError(ValueError):
    pass


class OnsetType(str, Enum):
    NONE = "none"
    SOFT = "soft"
    HARD = "hard"
    CLOSE = "close"


class SyllableContour(str, Enum):
    PARALLEL = "parallel"
    CONVERGING = "converging"
    DIVERGING = "diverging"


class WidthClass(IntEnum):
    UNISON = 0
    MINOR_THIRD = 1
    PERFECT_FOURTH = 2
    PERFECT_FIFTH = 3
    OCTAVE = 4


WIDTH_CLASS_RATIO = {
    WidthClass.UNISON: (1, 1),
    WidthClass.MINOR_THIRD: (6, 5),
    WidthClass.PERFECT_FOURTH: (4, 3),
    WidthClass.PERFECT_FIFTH: (3, 2),
    WidthClass.OCTAVE: (2, 1),
}


def width_class_ratio(width: WidthClass | int) -> tuple[int, int]:
    cls = WidthClass(int(width))
    return WIDTH_CLASS_RATIO[cls]


def _require_dict(value: Any, ctx: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ScoreValidationError(f"{ctx} must be an object")
    return value


def _require_list(value: Any, ctx: str) -> List[Any]:
    if not isinstance(value, list):
        raise ScoreValidationError(f"{ctx} must be an array")
    return value


def _get_required(value: Dict[str, Any], key: str, ctx: str) -> Any:
    if key not in value:
        raise ScoreValidationError(f"Missing required field {ctx}.{key}")
    return value[key]


@dataclass
class GlobalParams:
    tempo_bpm: float
    ticks_per_beat: int
    concert_a_hz: float

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GlobalParams":
        data = _require_dict(data, "global")
        return cls(
            tempo_bpm=float(_get_required(data, "tempo_bpm", "global")),
            ticks_per_beat=int(_get_required(data, "ticks_per_beat", "global")),
            concert_a_hz=float(_get_required(data, "concert_a_hz", "global")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tempo_bpm": self.tempo_bpm,
            "ticks_per_beat": self.ticks_per_beat,
            "concert_a_hz": self.concert_a_hz,
        }


@dataclass
class WhistleTimbre:
    attack_ms: Optional[float] = None
    release_ms: Optional[float] = None
    vibrato_cents: Optional[float] = None
    vibrato_hz: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WhistleTimbre":
        data = _require_dict(data, "speaker.whistle_timbre")
        return cls(
            attack_ms=float(data["attack_ms"]) if "attack_ms" in data else None,
            release_ms=float(data["release_ms"]) if "release_ms" in data else None,
            vibrato_cents=float(data["vibrato_cents"]) if "vibrato_cents" in data else None,
            vibrato_hz=float(data["vibrato_hz"]) if "vibrato_hz" in data else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.attack_ms is not None:
            out["attack_ms"] = self.attack_ms
        if self.release_ms is not None:
            out["release_ms"] = self.release_ms
        if self.vibrato_cents is not None:
            out["vibrato_cents"] = self.vibrato_cents
        if self.vibrato_hz is not None:
            out["vibrato_hz"] = self.vibrato_hz
        return out


@dataclass
class ClackTimbre:
    instrument: Optional[str] = None
    hard_midi: Optional[int] = None
    soft_midi: Optional[int] = None
    gain_db: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ClackTimbre":
        data = _require_dict(data, "speaker.clack_timbre")
        return cls(
            instrument=str(data["instrument"]) if "instrument" in data else None,
            hard_midi=int(data["hard_midi"]) if "hard_midi" in data else None,
            soft_midi=int(data["soft_midi"]) if "soft_midi" in data else None,
            gain_db=float(data["gain_db"]) if "gain_db" in data else None,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if self.instrument is not None:
            out["instrument"] = self.instrument
        if self.hard_midi is not None:
            out["hard_midi"] = self.hard_midi
        if self.soft_midi is not None:
            out["soft_midi"] = self.soft_midi
        if self.gain_db is not None:
            out["gain_db"] = self.gain_db
        return out


@dataclass
class Speaker:
    id: str
    channel: int
    instrument: str
    base_register_midi: int
    name: Optional[str] = None
    whistle_timbre: WhistleTimbre = field(default_factory=WhistleTimbre)
    clack_timbre: ClackTimbre = field(default_factory=ClackTimbre)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Speaker":
        data = _require_dict(data, "speaker")
        return cls(
            id=str(_get_required(data, "id", "speaker")),
            name=str(data["name"]) if "name" in data else None,
            channel=int(_get_required(data, "channel", "speaker")),
            instrument=str(_get_required(data, "instrument", "speaker")),
            base_register_midi=int(_get_required(data, "base_register_midi", "speaker")),
            whistle_timbre=WhistleTimbre.from_dict(data.get("whistle_timbre", {})),
            clack_timbre=ClackTimbre.from_dict(data.get("clack_timbre", {})),
        )

    def to_dict(self) -> Dict[str, Any]:
        out = {
            "id": self.id,
            "channel": self.channel,
            "instrument": self.instrument,
            "base_register_midi": self.base_register_midi,
            "whistle_timbre": self.whistle_timbre.to_dict(),
            "clack_timbre": self.clack_timbre.to_dict(),
        }
        if self.name is not None:
            out["name"] = self.name
        return out


@dataclass
class AnchorPoint:
    pos: float
    upper_midi: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AnchorPoint":
        data = _require_dict(data, "anchor_point")
        pos = float(_get_required(data, "pos", "anchor_point"))
        if pos < 0.0 or pos > 1.0:
            raise ScoreValidationError("anchor_point.pos must be in [0,1]")
        return cls(pos=pos, upper_midi=int(_get_required(data, "upper_midi", "anchor_point")))

    def to_dict(self) -> Dict[str, Any]:
        return {"pos": self.pos, "upper_midi": self.upper_midi}


@dataclass
class Tune:
    class_id: str
    contour: str
    terminal: str
    range: str
    timing: str
    anchor_points: List[AnchorPoint]
    mood_cluster: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Tune":
        data = _require_dict(data, "utterance.tune")
        points = [AnchorPoint.from_dict(item) for item in _require_list(data.get("anchor_points", []), "tune.anchor_points")]
        return cls(
            class_id=str(_get_required(data, "class", "tune")),
            contour=str(_get_required(data, "contour", "tune")),
            terminal=str(_get_required(data, "terminal", "tune")),
            range=str(_get_required(data, "range", "tune")),
            timing=str(_get_required(data, "timing", "tune")),
            anchor_points=points,
            mood_cluster=str(_get_required(data, "mood_cluster", "tune")),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class": self.class_id,
            "contour": self.contour,
            "terminal": self.terminal,
            "range": self.range,
            "timing": self.timing,
            "anchor_points": [point.to_dict() for point in self.anchor_points],
            "mood_cluster": self.mood_cluster,
        }


@dataclass
class Syllable:
    onset: OnsetType
    contour: SyllableContour
    width: WidthClass
    duration_ticks: int
    clack_offset_ticks: int = 0
    whistle_offset_ticks: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Syllable":
        data = _require_dict(data, "word.syllable")
        try:
            onset = OnsetType(str(_get_required(data, "onset", "syllable")))
        except ValueError as exc:
            raise ScoreValidationError(f"Invalid syllable.onset: {data.get('onset')}") from exc
        try:
            contour = SyllableContour(str(_get_required(data, "contour", "syllable")))
        except ValueError as exc:
            raise ScoreValidationError(f"Invalid syllable.contour: {data.get('contour')}") from exc
        try:
            width = WidthClass(int(_get_required(data, "width", "syllable")))
        except ValueError as exc:
            raise ScoreValidationError(f"Invalid syllable.width: {data.get('width')}") from exc
        duration = int(_get_required(data, "duration_ticks", "syllable"))
        if duration <= 0:
            raise ScoreValidationError("syllable.duration_ticks must be > 0")
        return cls(
            onset=onset,
            contour=contour,
            width=width,
            duration_ticks=duration,
            clack_offset_ticks=int(data.get("clack_offset_ticks", 0)),
            whistle_offset_ticks=int(data.get("whistle_offset_ticks", 0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "onset": self.onset.value,
            "contour": self.contour.value,
            "width": int(self.width),
            "duration_ticks": self.duration_ticks,
            "clack_offset_ticks": self.clack_offset_ticks,
            "whistle_offset_ticks": self.whistle_offset_ticks,
        }


@dataclass
class Word:
    romanized: str
    syllables: List[Syllable]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Word":
        data = _require_dict(data, "word")
        return cls(
            romanized=str(_get_required(data, "romanized", "word")),
            syllables=[Syllable.from_dict(item) for item in _require_list(data.get("syllables", []), "word.syllables")],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {"romanized": self.romanized, "syllables": [syllable.to_dict() for syllable in self.syllables]}


@dataclass
class Utterance:
    id: str
    speaker: str
    start_tick: int
    text: str
    mood: str
    tune: Tune
    words: List[Word]
    duration_ticks: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Utterance":
        data = _require_dict(data, "utterance")
        duration = int(_get_required(data, "duration_ticks", "utterance"))
        if duration < 0:
            raise ScoreValidationError("utterance.duration_ticks must be >= 0")
        return cls(
            id=str(_get_required(data, "id", "utterance")),
            speaker=str(_get_required(data, "speaker", "utterance")),
            start_tick=int(_get_required(data, "start_tick", "utterance")),
            text=str(_get_required(data, "text", "utterance")),
            mood=str(_get_required(data, "mood", "utterance")),
            tune=Tune.from_dict(_get_required(data, "tune", "utterance")),
            words=[Word.from_dict(item) for item in _require_list(data.get("words", []), "utterance.words")],
            duration_ticks=duration,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "speaker": self.speaker,
            "start_tick": self.start_tick,
            "text": self.text,
            "mood": self.mood,
            "tune": self.tune.to_dict(),
            "words": [word.to_dict() for word in self.words],
            "duration_ticks": self.duration_ticks,
        }


@dataclass
class FitherScore:
    global_params: GlobalParams
    speakers: Dict[str, Speaker]
    utterances: List[Utterance]
    format: str = FORMAT_NAME

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FitherScore":
        data = _require_dict(data, "score")
        fmt = str(_get_required(data, "format", "score"))
        if fmt != FORMAT_NAME:
            raise ScoreValidationError(f"score.format must be '{FORMAT_NAME}'")

        speakers_raw = _require_dict(_get_required(data, "speakers", "score"), "score.speakers")
        speakers: Dict[str, Speaker] = {}
        for speaker_id, payload in speakers_raw.items():
            speaker = Speaker.from_dict(payload)
            if speaker.id != speaker_id:
                raise ScoreValidationError(
                    f"Speaker map key '{speaker_id}' does not match speaker.id '{speaker.id}'"
                )
            speakers[speaker_id] = speaker

        utterances = [Utterance.from_dict(item) for item in _require_list(_get_required(data, "utterances", "score"), "score.utterances")]
        for utterance in utterances:
            if utterance.speaker not in speakers:
                raise ScoreValidationError(
                    f"Utterance '{utterance.id}' references unknown speaker '{utterance.speaker}'"
                )

        return cls(
            format=fmt,
            global_params=GlobalParams.from_dict(_get_required(data, "global", "score")),
            speakers=speakers,
            utterances=utterances,
        )

    @classmethod
    def from_json(cls, text: str) -> "FitherScore":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ScoreValidationError(f"Invalid JSON: {exc}") from exc
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": self.format,
            "global": self.global_params.to_dict(),
            "speakers": {speaker_id: speaker.to_dict() for speaker_id, speaker in self.speakers.items()},
            "utterances": [utterance.to_dict() for utterance in self.utterances],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

