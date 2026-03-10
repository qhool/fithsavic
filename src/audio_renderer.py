from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mido
import math

from src.score_format import FitherScore, OnsetType, Syllable, SyllableContour, WidthClass, width_class_ratio


@dataclass
class AudioRenderOptions:
    sample_rate: int = 44100
    soundfont_path: str = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    mp3_quality: int = 2


def _tempo_bpm_to_microseconds(tempo_bpm: float) -> int:
    return int(60_000_000 / tempo_bpm)


def _interpolate_upper_midi(utterance, rel_pos: float) -> int:
    points = utterance.tune.anchor_points
    if not points:
        return 84
    if rel_pos <= points[0].pos:
        return points[0].upper_midi
    if rel_pos >= points[-1].pos:
        return points[-1].upper_midi

    for left, right in zip(points, points[1:]):
        if left.pos <= rel_pos <= right.pos:
            span = max(right.pos - left.pos, 1e-6)
            t = (rel_pos - left.pos) / span
            midi = left.upper_midi + (right.upper_midi - left.upper_midi) * t
            return int(round(midi))
    return points[-1].upper_midi


def _interpolate_upper_midi_float(utterance, rel_pos: float) -> float:
    points = utterance.tune.anchor_points
    if not points:
        return 84.0
    if rel_pos <= points[0].pos:
        return float(points[0].upper_midi)
    if rel_pos >= points[-1].pos:
        return float(points[-1].upper_midi)

    for left, right in zip(points, points[1:]):
        if left.pos <= rel_pos <= right.pos:
            span = max(right.pos - left.pos, 1e-6)
            t = (rel_pos - left.pos) / span
            return left.upper_midi + (right.upper_midi - left.upper_midi) * t
    return float(points[-1].upper_midi)


def _ratio_to_semitones(width: WidthClass) -> int:
    hi, lo = width_class_ratio(width)
    ratio = hi / lo
    semitones = 12.0 * math.log2(ratio)
    return int(round(semitones))


def _schedule_note(
    events: List[Tuple[int, mido.Message]],
    channel: int,
    note: int,
    velocity: int,
    start_tick: int,
    duration_ticks: int,
) -> None:
    start_tick = max(0, int(start_tick))
    end_tick = max(start_tick + 1, int(start_tick + duration_ticks))
    events.append((start_tick, mido.Message("note_on", channel=channel, note=note, velocity=velocity, time=0)))
    events.append((end_tick, mido.Message("note_off", channel=channel, note=note, velocity=0, time=0)))


def _schedule_clack(events: List[Tuple[int, mido.Message]], note: int, tick: int, velocity: int = 96) -> None:
    # MIDI channel 10 (index 9) is percussion by convention.
    _schedule_note(events, channel=9, note=note, velocity=velocity, start_tick=tick, duration_ticks=32)


def _pitchwheel_from_semitone_offset(semitone_offset: float, bend_range_semitones: int) -> int:
    if bend_range_semitones <= 0:
        return 0
    value = int(round((semitone_offset / bend_range_semitones) * 8192))
    return max(-8192, min(8191, value))


def _schedule_pitch_bend_ramp(
    events: List[Tuple[int, mido.Message]],
    channel: int,
    start_tick: int,
    duration_ticks: int,
    start_pitchwheel: int,
    end_pitchwheel: int,
    steps: int = 5,
) -> None:
    duration_ticks = max(1, int(duration_ticks))
    steps = max(1, int(steps))
    for step in range(steps + 1):
        t = step / steps
        tick = start_tick + int(round(duration_ticks * t))
        pitch = int(round(start_pitchwheel + (end_pitchwheel - start_pitchwheel) * t))
        events.append((tick, mido.Message("pitchwheel", channel=channel, pitch=pitch, time=0)))


def _add_pitch_bend_range_setup(
    track: mido.MidiTrack,
    channel: int,
    semitones: int,
) -> None:
    # RPN 0,0 (pitch bend range), data entry MSB=semitones, LSB=0 cents.
    track.append(mido.Message("control_change", channel=channel, control=101, value=0, time=0))
    track.append(mido.Message("control_change", channel=channel, control=100, value=0, time=0))
    track.append(mido.Message("control_change", channel=channel, control=6, value=max(0, min(24, semitones)), time=0))
    track.append(mido.Message("control_change", channel=channel, control=38, value=0, time=0))
    # Deselect RPN.
    track.append(mido.Message("control_change", channel=channel, control=101, value=127, time=0))
    track.append(mido.Message("control_change", channel=channel, control=100, value=127, time=0))


def _gm_program_for_instrument(name: str) -> int:
    # GM program numbers are 0-based in MIDI messages.
    mapping = {
        "piccolo": 72,
        "flute": 73,
        "alto flute": 73,
        "oboe": 68,
        "clarinet": 71,
    }
    return mapping.get(name.lower().strip(), 73)


def _contour_end_interval(
    contour: SyllableContour,
    current_interval: int,
    previous_interval: int | None,
    next_interval: int | None,
) -> int:
    if contour == SyllableContour.PARALLEL:
        return current_interval

    if contour == SyllableContour.CONVERGING:
        neighbor = next_interval if next_interval is not None else previous_interval
        if neighbor is None:
            return max(1, current_interval - max(1, current_interval // 2))
        diff = neighbor - current_interval
        step = max(1, math.ceil(abs(diff) / 2))
        return max(1, current_interval + (_sign(diff) * step))

    # DIVERGING: move away from adjacent interval by at least half the distance.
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


def _event_priority(msg: mido.Message) -> int:
    if msg.type == "note_off":
        return 0
    if msg.type in {"pitchwheel", "control_change", "program_change"}:
        return 1
    if msg.type == "note_on":
        return 2
    return 3


def _speaker_whistle_channel(channel_1_based: int) -> int:
    channel = max(0, min(15, channel_1_based - 1))
    if channel == 9:
        # Keep channel 10 reserved for percussion.
        channel = 10
    return channel


def _append_sorted_events(track: mido.MidiTrack, events: List[Tuple[int, mido.Message]]) -> None:
    events.sort(key=lambda item: (item[0], _event_priority(item[1])))
    last_tick = 0
    for abs_tick, msg in events:
        msg.time = max(0, abs_tick - last_tick)
        track.append(msg)
        last_tick = abs_tick


def _collect_speaker_stem_events(
    score: FitherScore, pitch_bend_range: int
) -> Tuple[
    Dict[str, List[Tuple[int, mido.Message]]],
    Dict[str, List[Tuple[int, mido.Message]]],
    Dict[str, List[Tuple[int, mido.Message]]],
]:
    high_events: Dict[str, List[Tuple[int, mido.Message]]] = {
        speaker_id: [] for speaker_id in score.speakers.keys()
    }
    low_events: Dict[str, List[Tuple[int, mido.Message]]] = {
        speaker_id: [] for speaker_id in score.speakers.keys()
    }
    clack_events: Dict[str, List[Tuple[int, mido.Message]]] = {
        speaker_id: [] for speaker_id in score.speakers.keys()
    }

    for utterance in score.utterances:
        speaker = score.speakers[utterance.speaker]
        channel = _speaker_whistle_channel(speaker.channel)
        total_syllable_ticks = sum(
            syllable.duration_ticks for word in utterance.words for syllable in word.syllables
        )
        gap_count = max(len(utterance.words) - 1, 0)
        inferred_word_gap = 0
        if gap_count > 0:
            inferred_word_gap = max(0, (utterance.duration_ticks - total_syllable_ticks) // gap_count)

        syllable_stream: List[Tuple[int, Syllable]] = []
        cursor = utterance.start_tick
        for word_index, word in enumerate(utterance.words):
            for syllable in word.syllables:
                syllable_stream.append((cursor, syllable))
                cursor += syllable.duration_ticks
            if word_index < len(utterance.words) - 1:
                cursor += inferred_word_gap

        total_ticks = max(utterance.duration_ticks, 1)
        interval_stream = [_ratio_to_semitones(syllable.width) for _, syllable in syllable_stream]

        for i, (cursor, syllable) in enumerate(syllable_stream):
            midpoint = cursor + max(1, syllable.duration_ticks) // 2
            rel_pos = (midpoint - utterance.start_tick) / total_ticks
            upper = _interpolate_upper_midi(utterance, rel_pos)
            register_shift = speaker.base_register_midi - 79
            upper = max(0, min(127, upper + register_shift))
            interval = interval_stream[i]
            previous_interval = interval_stream[i - 1] if i > 0 else None
            next_interval = interval_stream[i + 1] if i < len(interval_stream) - 1 else None
            end_interval = _contour_end_interval(
                syllable.contour, interval, previous_interval, next_interval
            )
            lower = max(0, upper - interval)
            lower_end = max(0, upper - end_interval)

            whistle_start = cursor + syllable.whistle_offset_ticks
            duration = max(1, syllable.duration_ticks - syllable.whistle_offset_ticks)

            rel_start = (whistle_start - utterance.start_tick) / total_ticks
            rel_end = ((whistle_start + duration) - utterance.start_tick) / total_ticks
            upper_start_f = _interpolate_upper_midi_float(utterance, rel_start) + register_shift
            upper_end_f = _interpolate_upper_midi_float(utterance, rel_end) + register_shift

            _schedule_note(high_events[utterance.speaker], channel, upper, 84, whistle_start, duration)

            if syllable.contour == SyllableContour.PARALLEL:
                _schedule_note(low_events[utterance.speaker], channel, lower, 76, whistle_start, duration)
            else:
                first = max(1, duration // 2)
                second = max(1, duration - first)
                _schedule_note(low_events[utterance.speaker], channel, lower, 74, whistle_start, first)
                _schedule_note(
                    low_events[utterance.speaker],
                    channel,
                    lower_end,
                    74,
                    whistle_start + first,
                    second,
                )

            upper_note = upper
            start_bend = _pitchwheel_from_semitone_offset(
                upper_start_f - upper_note, pitch_bend_range
            )
            end_bend = _pitchwheel_from_semitone_offset(
                upper_end_f - upper_note, pitch_bend_range
            )
            _schedule_pitch_bend_ramp(
                high_events[utterance.speaker],
                channel=channel,
                start_tick=whistle_start,
                duration_ticks=duration,
                start_pitchwheel=start_bend,
                end_pitchwheel=end_bend,
                steps=6,
            )

            if syllable.onset != OnsetType.NONE:
                if syllable.onset == OnsetType.SOFT:
                    clack_note = speaker.clack_timbre.soft_midi or 77
                else:
                    clack_note = speaker.clack_timbre.hard_midi or 76
                _schedule_clack(
                    clack_events[utterance.speaker],
                    note=clack_note,
                    tick=cursor + syllable.clack_offset_ticks,
                )

    return high_events, low_events, clack_events


def write_score_to_midi(score: FitherScore, midi_path: str | Path) -> Path:
    midi_path = Path(midi_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(ticks_per_beat=score.global_params.ticks_per_beat)

    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=_tempo_bpm_to_microseconds(score.global_params.tempo_bpm), time=0))
    mid.tracks.append(tempo_track)

    whistle_tracks: Dict[str, List[Tuple[int, mido.Message]]] = {speaker_id: [] for speaker_id in score.speakers.keys()}
    clack_events: List[Tuple[int, mido.Message]] = []
    pitch_bend_range = 12

    for utterance in score.utterances:
        speaker = score.speakers[utterance.speaker]
        channel = _speaker_whistle_channel(speaker.channel)
        total_syllable_ticks = sum(
            syllable.duration_ticks for word in utterance.words for syllable in word.syllables
        )
        gap_count = max(len(utterance.words) - 1, 0)
        inferred_word_gap = 0
        if gap_count > 0:
            inferred_word_gap = max(0, (utterance.duration_ticks - total_syllable_ticks) // gap_count)

        # Flatten syllables so contour shaping can reference adjacent intervals.
        syllable_stream: List[Tuple[int, Syllable]] = []
        cursor = utterance.start_tick
        for word_index, word in enumerate(utterance.words):
            for syllable in word.syllables:
                syllable_stream.append((cursor, syllable))
                cursor += syllable.duration_ticks
            if word_index < len(utterance.words) - 1:
                cursor += inferred_word_gap

        total_ticks = max(utterance.duration_ticks, 1)
        interval_stream = [_ratio_to_semitones(syllable.width) for _, syllable in syllable_stream]

        for i, (cursor, syllable) in enumerate(syllable_stream):
            midpoint = cursor + max(1, syllable.duration_ticks) // 2
            rel_pos = (midpoint - utterance.start_tick) / total_ticks
            upper = _interpolate_upper_midi(utterance, rel_pos)
            register_shift = speaker.base_register_midi - 79
            upper = max(0, min(127, upper + register_shift))
            interval = interval_stream[i]
            previous_interval = interval_stream[i - 1] if i > 0 else None
            next_interval = interval_stream[i + 1] if i < len(interval_stream) - 1 else None
            end_interval = _contour_end_interval(
                syllable.contour, interval, previous_interval, next_interval
            )
            lower = max(0, upper - interval)
            lower_end = max(0, upper - end_interval)

            whistle_start = cursor + syllable.whistle_offset_ticks
            duration = max(1, syllable.duration_ticks - syllable.whistle_offset_ticks)

            rel_start = (whistle_start - utterance.start_tick) / total_ticks
            rel_end = ((whistle_start + duration) - utterance.start_tick) / total_ticks
            upper_start_f = _interpolate_upper_midi_float(utterance, rel_start) + register_shift
            upper_end_f = _interpolate_upper_midi_float(utterance, rel_end) + register_shift

            if syllable.contour == SyllableContour.PARALLEL:
                _schedule_note(whistle_tracks[utterance.speaker], channel, upper, 84, whistle_start, duration)
                _schedule_note(whistle_tracks[utterance.speaker], channel, lower, 76, whistle_start, duration)
            else:
                first = max(1, duration // 2)
                second = max(1, duration - first)
                _schedule_note(whistle_tracks[utterance.speaker], channel, upper, 84, whistle_start, duration)
                _schedule_note(whistle_tracks[utterance.speaker], channel, lower, 74, whistle_start, first)
                _schedule_note(
                    whistle_tracks[utterance.speaker],
                    channel,
                    lower_end,
                    74,
                    whistle_start + first,
                    second,
                )

            upper_note = upper
            start_bend = _pitchwheel_from_semitone_offset(upper_start_f - upper_note, pitch_bend_range)
            end_bend = _pitchwheel_from_semitone_offset(upper_end_f - upper_note, pitch_bend_range)
            _schedule_pitch_bend_ramp(
                whistle_tracks[utterance.speaker],
                channel=channel,
                start_tick=whistle_start,
                duration_ticks=duration,
                start_pitchwheel=start_bend,
                end_pitchwheel=end_bend,
                steps=6,
            )

            if syllable.onset != OnsetType.NONE:
                if syllable.onset == OnsetType.SOFT:
                    clack_note = speaker.clack_timbre.soft_midi or 77
                else:
                    clack_note = speaker.clack_timbre.hard_midi or 76
                _schedule_clack(clack_events, note=clack_note, tick=cursor + syllable.clack_offset_ticks)

    for speaker_id, events in whistle_tracks.items():
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=f"{speaker_id}-whistle", time=0))
        speaker = score.speakers[speaker_id]
        channel = max(0, min(15, speaker.channel - 1))
        if channel == 9:
            channel = 10
        track.append(
            mido.Message(
                "program_change",
                channel=channel,
                program=_gm_program_for_instrument(speaker.instrument),
                time=0,
            )
        )
        _add_pitch_bend_range_setup(track, channel=channel, semitones=pitch_bend_range)
        events.append((0, mido.Message("pitchwheel", channel=channel, pitch=0, time=0)))
        _append_sorted_events(track, events)
        track.append(mido.Message("pitchwheel", channel=channel, pitch=0, time=0))
        mid.tracks.append(track)

    clack_track = mido.MidiTrack()
    clack_track.append(mido.MetaMessage("track_name", name="clacks", time=0))
    _append_sorted_events(clack_track, clack_events)
    mid.tracks.append(clack_track)

    mid.save(str(midi_path))
    return midi_path


def write_score_tracks_to_wav(
    score: FitherScore, tracks_dir: str | Path, options: AudioRenderOptions
) -> List[Path]:
    tracks_dir = Path(tracks_dir)
    tracks_dir.mkdir(parents=True, exist_ok=True)
    midi_dir = tracks_dir / "midi"
    midi_dir.mkdir(parents=True, exist_ok=True)
    pitch_bend_range = 12

    high_events, low_events, clack_events = _collect_speaker_stem_events(
        score, pitch_bend_range
    )
    written_wavs: List[Path] = []

    def _render_track(
        speaker_id: str, suffix: str, events: List[Tuple[int, mido.Message]], is_clack: bool
    ) -> None:
        speaker = score.speakers[speaker_id]
        midi_path = midi_dir / f"{speaker_id}.{suffix}.mid"
        wav_path = tracks_dir / f"{speaker_id}.{suffix}.wav"

        mid = mido.MidiFile(ticks_per_beat=score.global_params.ticks_per_beat)
        tempo_track = mido.MidiTrack()
        tempo_track.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=_tempo_bpm_to_microseconds(score.global_params.tempo_bpm),
                time=0,
            )
        )
        mid.tracks.append(tempo_track)

        track = mido.MidiTrack()
        track.append(
            mido.MetaMessage("track_name", name=f"{speaker_id}-{suffix}", time=0)
        )
        if not is_clack:
            channel = _speaker_whistle_channel(speaker.channel)
            track.append(
                mido.Message(
                    "program_change",
                    channel=channel,
                    program=_gm_program_for_instrument(speaker.instrument),
                    time=0,
                )
            )
            _add_pitch_bend_range_setup(track, channel=channel, semitones=pitch_bend_range)
            events.append((0, mido.Message("pitchwheel", channel=channel, pitch=0, time=0)))
            _append_sorted_events(track, events)
            track.append(mido.Message("pitchwheel", channel=channel, pitch=0, time=0))
        else:
            _append_sorted_events(track, events)
        mid.tracks.append(track)

        mid.save(str(midi_path))
        render_midi_to_wav(midi_path, wav_path, options)
        written_wavs.append(wav_path)

    for speaker_id in score.speakers.keys():
        _render_track(speaker_id, "high", high_events[speaker_id], is_clack=False)
        _render_track(speaker_id, "low", low_events[speaker_id], is_clack=False)
        _render_track(speaker_id, "clack", clack_events[speaker_id], is_clack=True)

    return written_wavs


def render_midi_to_wav(midi_path: str | Path, wav_path: str | Path, options: AudioRenderOptions) -> Path:
    midi_path = Path(midi_path)
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "fluidsynth",
            "-ni",
            options.soundfont_path,
            str(midi_path),
            "-F",
            str(wav_path),
            "-r",
            str(options.sample_rate),
        ],
        check=True,
    )
    return wav_path


def render_wav_to_mp3(wav_path: str | Path, mp3_path: str | Path, options: AudioRenderOptions) -> Path:
    wav_path = Path(wav_path)
    mp3_path = Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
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
    return mp3_path
