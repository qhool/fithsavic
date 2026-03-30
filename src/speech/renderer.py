from __future__ import annotations

import math
import subprocess
import time
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mido

from src.core.speech_models import EqualScale, NoteEvent, RatioScale, Score, Speaker, SpeakerFileRef
from src.logging_utils import get_logger

MIDI_TICKS_PER_SECOND = 1000

logger = get_logger(__name__)


@dataclass
class AudioRenderOptions:
    sample_rate: int = 44100
    soundfont_path: str = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    mp3_quality: int = 2


def _tempo_bpm_to_microseconds(tempo_bpm: float) -> int:
    return int(60_000_000 / tempo_bpm)


def _contour_end_interval(
    contour,
    current_interval: int,
    previous_interval: int | None,
    next_interval: int | None,
) -> int:
    contour_value = getattr(contour, "value", contour)
    if contour_value == "parallel":
        return current_interval

    if contour_value == "converging":
        neighbor = next_interval if next_interval is not None else previous_interval
        if neighbor is None:
            return max(1, current_interval - max(1, current_interval // 2))
        diff = neighbor - current_interval
        step = max(1, math.ceil(abs(diff) / 2))
        return max(1, current_interval + (_sign(diff) * step))

    neighbor = previous_interval if previous_interval is not None else next_interval
    if neighbor is None:
        return current_interval + max(1, current_interval // 2)
    diff = current_interval - neighbor
    direction = _sign(diff) if diff != 0 else 1
    step = max(1, math.ceil(abs(diff) / 2))
    return max(1, current_interval + (direction * step))


def _sign(value: int) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _pitchwheel_from_semitone_offset(semitone_offset: float, bend_range_semitones: int) -> int:
    if bend_range_semitones <= 0:
        return 0
    value = int(round((semitone_offset / bend_range_semitones) * 8192))
    return max(-8192, min(8191, value))


def _schedule_note(
    events: List[Tuple[int, mido.Message]],
    channel: int,
    note: int,
    velocity: int,
    start_tick: int,
    duration_ticks: int,
    *,
    pitch_bend: int = 0,
) -> None:
    start_tick = max(0, int(start_tick))
    end_tick = max(start_tick + 1, int(start_tick + duration_ticks))
    if pitch_bend:
        events.append((start_tick, mido.Message("pitchwheel", channel=channel, pitch=pitch_bend, time=0)))
    events.append((start_tick, mido.Message("note_on", channel=channel, note=note, velocity=velocity, time=0)))
    events.append((end_tick, mido.Message("note_off", channel=channel, note=note, velocity=0, time=0)))
    if pitch_bend:
        events.append((end_tick, mido.Message("pitchwheel", channel=channel, pitch=0, time=0)))


def _schedule_clack(
    events: List[Tuple[int, mido.Message]],
    note: int,
    tick: int,
    velocity: int = 96,
) -> None:
    _schedule_note(events, channel=9, note=note, velocity=velocity, start_tick=tick, duration_ticks=32)


def _event_priority(msg: mido.Message) -> int:
    if msg.type == "note_off":
        return 0
    if msg.type in {"pitchwheel", "control_change", "program_change"}:
        return 1
    if msg.type == "note_on":
        return 2
    return 3


def _append_sorted_events(track: mido.MidiTrack, events: List[Tuple[int, mido.Message]]) -> None:
    events.sort(key=lambda item: (item[0], _event_priority(item[1])))
    last_tick = 0
    for abs_tick, msg in events:
        msg.time = max(0, abs_tick - last_tick)
        track.append(msg)
        last_tick = abs_tick


def _add_pitch_bend_range_setup(track: mido.MidiTrack, channel: int, semitones: int) -> None:
    track.append(mido.Message("control_change", channel=channel, control=101, value=0, time=0))
    track.append(mido.Message("control_change", channel=channel, control=100, value=0, time=0))
    track.append(mido.Message("control_change", channel=channel, control=6, value=max(0, min(24, semitones)), time=0))
    track.append(mido.Message("control_change", channel=channel, control=38, value=0, time=0))
    track.append(mido.Message("control_change", channel=channel, control=101, value=127, time=0))
    track.append(mido.Message("control_change", channel=channel, control=100, value=127, time=0))


def _gm_program_for_instrument(name: str | None) -> int:
    mapping = {
        "piccolo": 72,
        "flute": 73,
        "alto flute": 73,
        "oboe": 68,
        "clarinet": 71,
    }
    if not name:
        return 73
    return mapping.get(name.lower().strip(), 73)


def _speaker_upper_channel(channel_1_based: int | None) -> int:
    channel = max(0, min(15, (channel_1_based or 1) - 1))
    if channel == 9:
        channel = 10
    return channel


def _speaker_lower_channel(channel_1_based: int | None) -> int:
    channel = _speaker_upper_channel(channel_1_based) + 1
    if channel == 9:
        channel += 1
    return max(0, min(15, channel))


def _inline_speakers_or_raise(score: Score) -> dict[str, Speaker]:
    if isinstance(score.speakers, SpeakerFileRef):
        logger.error("Renderer received unresolved external speaker reference path=%s", score.speakers.path)
        raise ValueError("rendering requires inline speaker metadata; external speaker references are not resolved here")
    return score.speakers


def _score_tempo_bpm(score: Score) -> float:
    del score
    return 60.0


def _score_ticks_per_beat(score: Score) -> int:
    del score
    return MIDI_TICKS_PER_SECOND


def _seconds_to_midi_ticks(score: Score, seconds: float) -> int:
    del score
    return int(round(seconds * MIDI_TICKS_PER_SECOND))


def _scale_period_semitones(scale: EqualScale | RatioScale) -> float:
    return 12.0 * math.log2(scale.period_ratio)


def _relative_pitch_to_midi_float(score: Score, speaker: Speaker, pitch) -> float:
    scale = score.global_.scale
    base_register = speaker.base_register_midi or 72
    if isinstance(scale, EqualScale):
        period = _scale_period_semitones(scale)
        offset = (pitch.degree * period / scale.divisions) + (pitch.octave * period) + pitch.alter
        return base_register + offset

    step_count = len(scale.steps)
    octave_adjust, step_index = divmod(pitch.degree, step_count)
    step = scale.steps[step_index]
    step_ratio = step.ratio_num / step.ratio_den
    offset = 12.0 * math.log2(step_ratio)
    offset += (pitch.octave + octave_adjust) * _scale_period_semitones(scale)
    offset += pitch.alter
    return base_register + offset


def _note_to_midi(
    score: Score,
    speaker: Speaker,
    note: NoteEvent,
    bend_range: int,
) -> tuple[int, int]:
    midi_float = _relative_pitch_to_midi_float(score, speaker, note.pitch)
    midi_note = max(0, min(127, int(round(midi_float))))
    bend = _pitchwheel_from_semitone_offset(midi_float - midi_note, bend_range)
    return midi_note, bend


def _collect_speaker_events(
    score: Score,
    bend_range: int,
) -> tuple[
    dict[str, List[Tuple[int, mido.Message]]],
    dict[str, List[Tuple[int, mido.Message]]],
    dict[str, List[Tuple[int, mido.Message]]],
]:
    speakers = _inline_speakers_or_raise(score)
    logger.info("Collecting MIDI events for %d speakers across %d chunks", len(speakers), len(score.chunks))
    high_events = {speaker_id: [] for speaker_id in speakers}
    low_events = {speaker_id: [] for speaker_id in speakers}
    clack_events = {speaker_id: [] for speaker_id in speakers}

    for chunk in score.chunks:
        logger.debug("Collecting events for chunk=%s speaker=%s", chunk.id, chunk.speaker)
        speaker = speakers[chunk.speaker]
        upper_channel = _speaker_upper_channel(speaker.channel)
        lower_channel = _speaker_lower_channel(speaker.channel)
        chunk_start_ticks = _seconds_to_midi_ticks(score, chunk.start)

        for note in chunk.upper_notes:
            midi_note, bend = _note_to_midi(score, speaker, note, bend_range)
            _schedule_note(
                high_events[chunk.speaker],
                upper_channel,
                midi_note,
                84,
                chunk_start_ticks + _seconds_to_midi_ticks(score, note.start),
                _seconds_to_midi_ticks(score, note.duration),
                pitch_bend=bend,
            )

        for note in chunk.lower_notes:
            midi_note, bend = _note_to_midi(score, speaker, note, bend_range)
            _schedule_note(
                low_events[chunk.speaker],
                lower_channel,
                midi_note,
                76,
                chunk_start_ticks + _seconds_to_midi_ticks(score, note.start),
                _seconds_to_midi_ticks(score, note.duration),
                pitch_bend=bend,
            )

        for clack in chunk.clacks:
            clack_note = 77 if clack.clack_type.value == "soft" else 76
            if speaker.clack_timbre is not None:
                if clack.clack_type.value == "soft" and speaker.clack_timbre.soft_midi is not None:
                    clack_note = speaker.clack_timbre.soft_midi
                elif clack.clack_type.value != "soft" and speaker.clack_timbre.hard_midi is not None:
                    clack_note = speaker.clack_timbre.hard_midi
            _schedule_clack(
                clack_events[chunk.speaker],
                note=clack_note,
                tick=chunk_start_ticks + _seconds_to_midi_ticks(score, clack.start),
            )

    return high_events, low_events, clack_events


def write_score_to_midi(score: Score, midi_path: str | Path) -> Path:
    speakers = _inline_speakers_or_raise(score)
    midi_path = Path(midi_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing score to MIDI path=%s speakers=%d", midi_path, len(speakers))

    mid = mido.MidiFile(ticks_per_beat=_score_ticks_per_beat(score))
    tempo_track = mido.MidiTrack()
    tempo_track.append(
        mido.MetaMessage(
            "set_tempo",
            tempo=_tempo_bpm_to_microseconds(_score_tempo_bpm(score)),
            time=0,
        )
    )
    mid.tracks.append(tempo_track)

    bend_range = 12
    high_events, low_events, clack_events = _collect_speaker_events(score, bend_range)

    for speaker_id, speaker in speakers.items():
        upper_track = mido.MidiTrack()
        upper_track.append(mido.MetaMessage("track_name", name=f"{speaker_id}-upper", time=0))
        upper_channel = _speaker_upper_channel(speaker.channel)
        upper_track.append(
            mido.Message(
                "program_change",
                channel=upper_channel,
                program=_gm_program_for_instrument(speaker.instrument),
                time=0,
            )
        )
        _add_pitch_bend_range_setup(upper_track, upper_channel, bend_range)
        _append_sorted_events(upper_track, high_events[speaker_id])
        mid.tracks.append(upper_track)

        lower_track = mido.MidiTrack()
        lower_track.append(mido.MetaMessage("track_name", name=f"{speaker_id}-lower", time=0))
        lower_channel = _speaker_lower_channel(speaker.channel)
        lower_track.append(
            mido.Message(
                "program_change",
                channel=lower_channel,
                program=_gm_program_for_instrument(speaker.instrument),
                time=0,
            )
        )
        _add_pitch_bend_range_setup(lower_track, lower_channel, bend_range)
        _append_sorted_events(lower_track, low_events[speaker_id])
        mid.tracks.append(lower_track)

    clack_track = mido.MidiTrack()
    clack_track.append(mido.MetaMessage("track_name", name="clacks", time=0))
    all_clacks: List[Tuple[int, mido.Message]] = []
    for speaker_id in speakers:
        all_clacks.extend(clack_events[speaker_id])
    _append_sorted_events(clack_track, all_clacks)
    mid.tracks.append(clack_track)

    mid.save(str(midi_path))
    logger.debug("Saved MIDI file path=%s tracks=%d", midi_path, len(mid.tracks))
    return midi_path


def write_score_tracks_to_wav(
    score: Score, tracks_dir: str | Path, options: AudioRenderOptions
) -> List[Path]:
    speakers = _inline_speakers_or_raise(score)
    tracks_dir = Path(tracks_dir)
    tracks_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Writing per-speaker WAV tracks to %s", tracks_dir)
    midi_dir = tracks_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    bend_range = 12
    high_events, low_events, clack_events = _collect_speaker_events(score, bend_range)
    written_wavs: List[Path] = []

    def _render_track(
        speaker_id: str,
        suffix: str,
        events: List[Tuple[int, mido.Message]],
        *,
        is_clack: bool,
        channel: int,
        instrument: str | None,
    ) -> None:
        midi_path = midi_dir / f"{speaker_id}.{suffix}.mid"
        wav_path = tracks_dir / f"{speaker_id}.{suffix}.wav"
        logger.debug("Rendering track speaker=%s suffix=%s midi=%s wav=%s", speaker_id, suffix, midi_path, wav_path)

        mid = mido.MidiFile(ticks_per_beat=_score_ticks_per_beat(score))
        tempo_track = mido.MidiTrack()
        tempo_track.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=_tempo_bpm_to_microseconds(_score_tempo_bpm(score)),
                time=0,
            )
        )
        mid.tracks.append(tempo_track)

        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=f"{speaker_id}-{suffix}", time=0))
        if not is_clack:
            track.append(
                mido.Message(
                    "program_change",
                    channel=channel,
                    program=_gm_program_for_instrument(instrument),
                    time=0,
                )
            )
            _add_pitch_bend_range_setup(track, channel, bend_range)
        _append_sorted_events(track, events)
        mid.tracks.append(track)

        mid.save(str(midi_path))
        render_midi_to_wav(midi_path, wav_path, options)
        written_wavs.append(wav_path)

    for speaker_id, speaker in speakers.items():
        _render_track(
            speaker_id,
            "high",
            high_events[speaker_id],
            is_clack=False,
            channel=_speaker_upper_channel(speaker.channel),
            instrument=speaker.instrument,
        )
        _render_track(
            speaker_id,
            "low",
            low_events[speaker_id],
            is_clack=False,
            channel=_speaker_lower_channel(speaker.channel),
            instrument=speaker.instrument,
        )
        _render_track(
            speaker_id,
            "clack",
            clack_events[speaker_id],
            is_clack=True,
            channel=9,
            instrument=None,
        )

    return written_wavs


def render_midi_to_wav(midi_path: str | Path, wav_path: str | Path, options: AudioRenderOptions) -> Path:
    midi_path = Path(midi_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Rendering MIDI to WAV midi=%s wav=%s sample_rate=%d", midi_path, wav_path, options.sample_rate)

    command = [
        "fluidsynth",
        "-ni",
        options.soundfont_path,
        str(midi_path),
        "-F",
        str(wav_path),
        "-r",
        str(options.sample_rate),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    midi_length = mido.MidiFile(str(midi_path)).length
    try:
        stdout, stderr = process.communicate(timeout=max(2.0, midi_length + 1.0))
    except subprocess.TimeoutExpired:
        logger.warning("fluidsynth timed out for %s; using fallback renderer", midi_path)
        process.kill()
        stdout, stderr = process.communicate()
        _render_midi_to_wav_fallback(midi_path, wav_path, options.sample_rate)
        return wav_path

    if process.returncode != 0:
        logger.critical(
            "fluidsynth failed midi=%s returncode=%d stderr=%s",
            midi_path,
            process.returncode,
            (stderr or stdout).strip(),
        )
        raise subprocess.CalledProcessError(
            process.returncode,
            process.args,
            output=stdout,
            stderr=stderr,
        )

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        logger.warning("fluidsynth produced no WAV output for %s; using fallback renderer", midi_path)
        _render_midi_to_wav_fallback(midi_path, wav_path, options.sample_rate)

    logger.debug("Rendered WAV path=%s", wav_path)
    return wav_path


def _render_midi_to_wav_fallback(
    midi_path: Path,
    wav_path: Path,
    sample_rate: int,
) -> None:
    logger.info("Using internal MIDI-to-WAV fallback midi=%s wav=%s", midi_path, wav_path)
    notes, total_duration = _extract_midi_notes(midi_path)
    sample_count = max(1, int(math.ceil((total_duration + 0.1) * sample_rate)))
    samples = [0.0] * sample_count

    for note in notes:
        start_index = max(0, int(note.start * sample_rate))
        end_index = min(sample_count, max(start_index + 1, int(math.ceil(note.end * sample_rate))))
        if end_index <= start_index:
            continue

        duration = max(note.end - note.start, 1e-3)
        amplitude = 0.12 * (note.velocity / 127.0)
        if note.channel == 9:
            _mix_clack(samples, start_index, end_index, sample_rate, amplitude)
            continue

        frequency = 440.0 * (2.0 ** ((note.note - 69 + note.bend_semitones) / 12.0))
        _mix_tone(samples, start_index, end_index, sample_rate, amplitude, frequency, duration)

    pcm = array(
        "h",
        (
            int(max(-1.0, min(1.0, sample)) * 32767)
            for sample in samples
        ),
    )
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _mix_tone(
    samples: list[float],
    start_index: int,
    end_index: int,
    sample_rate: int,
    amplitude: float,
    frequency: float,
    duration: float,
) -> None:
    attack = min(0.01, duration / 4.0)
    release = min(0.04, duration / 3.0)
    for index in range(start_index, end_index):
        rel_t = (index - start_index) / sample_rate
        remaining = duration - rel_t
        envelope = 1.0
        if attack > 0 and rel_t < attack:
            envelope = min(envelope, rel_t / attack)
        if release > 0 and remaining < release:
            envelope = min(envelope, max(0.0, remaining / release))
        sample = math.sin(2.0 * math.pi * frequency * rel_t)
        samples[index] += sample * amplitude * envelope


def _mix_clack(
    samples: list[float],
    start_index: int,
    end_index: int,
    sample_rate: int,
    amplitude: float,
) -> None:
    duration = max((end_index - start_index) / sample_rate, 1e-3)
    for index in range(start_index, end_index):
        rel_t = (index - start_index) / sample_rate
        decay = math.exp(-18.0 * rel_t / duration)
        sample = math.sin(2.0 * math.pi * 1600.0 * rel_t)
        sample += 0.6 * math.sin(2.0 * math.pi * 2300.0 * rel_t)
        sample += 0.35 * math.sin(2.0 * math.pi * 3100.0 * rel_t)
        samples[index] += sample * amplitude * decay * 0.35


@dataclass
class _RenderedMidiNote:
    start: float
    end: float
    note: int
    velocity: int
    channel: int
    bend_semitones: float


def _extract_midi_notes(midi_path: Path) -> tuple[list[_RenderedMidiNote], float]:
    logger.debug("Extracting MIDI notes from %s", midi_path)
    midi_file = mido.MidiFile(str(midi_path))
    tempo = 500_000
    current_time = 0.0
    current_bend = {channel: 0.0 for channel in range(16)}
    active_notes: dict[tuple[int, int], list[tuple[float, int, float]]] = {}
    rendered_notes: list[_RenderedMidiNote] = []

    for message in mido.merge_tracks(midi_file.tracks):
        current_time += mido.tick2second(message.time, midi_file.ticks_per_beat, tempo)
        if message.type == "set_tempo":
            tempo = message.tempo
            continue

        if message.type == "pitchwheel":
            current_bend[message.channel] = (message.pitch / 8192.0) * 12.0
            continue

        if message.type == "note_on" and message.velocity > 0:
            active_notes.setdefault((message.channel, message.note), []).append(
                (current_time, message.velocity, current_bend.get(message.channel, 0.0))
            )
            continue

        if message.type not in {"note_off", "note_on"}:
            continue

        key = (message.channel, message.note)
        instances = active_notes.get(key)
        if not instances:
            continue

        start, velocity, bend_semitones = instances.pop(0)
        rendered_notes.append(
            _RenderedMidiNote(
                start=start,
                end=max(start + 0.01, current_time),
                note=message.note,
                velocity=velocity,
                channel=message.channel,
                bend_semitones=bend_semitones,
            )
        )
        if not instances:
            del active_notes[key]

    for (channel, note), instances in active_notes.items():
        for start, velocity, bend_semitones in instances:
            rendered_notes.append(
                _RenderedMidiNote(
                    start=start,
                    end=max(start + 0.05, current_time + 0.05),
                    note=note,
                    velocity=velocity,
                    channel=channel,
                    bend_semitones=bend_semitones,
                )
            )

    total_duration = max((note.end for note in rendered_notes), default=max(current_time, 0.1))
    logger.debug("Extracted %d rendered MIDI notes duration=%s", len(rendered_notes), total_duration)
    return rendered_notes, total_duration


def render_wav_to_mp3(wav_path: str | Path, mp3_path: str | Path, options: AudioRenderOptions) -> Path:
    wav_path = Path(wav_path)
    mp3_path = Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Rendering WAV to MP3 wav=%s mp3=%s quality=%d", wav_path, mp3_path, options.mp3_quality)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            str(options.mp3_quality),
            str(mp3_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.debug("Rendered MP3 path=%s", mp3_path)
    return mp3_path
