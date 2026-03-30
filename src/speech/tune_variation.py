from __future__ import annotations

import random
from dataclasses import dataclass

from src.core.speech_models import CharacteristicTune, TuneAnchorPoint
from src.logging_utils import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class TuneVariationProfile:
    min_upper_midi: int = 60
    max_upper_midi: int = 96
    max_step_jump: int = 5
    max_anchor_shift: int = 2
    max_time_shift: float = 0.08
    range_scale_min: float = 0.9
    range_scale_max: float = 1.1


def vary_tune(
    tune: CharacteristicTune,
    profile: TuneVariationProfile,
    *,
    seed: int | None = None,
) -> CharacteristicTune:
    if not tune.anchor_points:
        logger.warning("Characteristic tune %s has no anchor points; returning original tune", tune.class_)
        return tune

    logger.debug(
        "Varying tune class=%s contour=%s anchors=%d seed=%s",
        tune.class_,
        tune.contour,
        len(tune.anchor_points),
        seed,
    )
    rng = random.Random(seed)
    base_points = [
        TuneAnchorPoint(pos=point.pos, upper_midi=point.upper_midi)
        for point in tune.anchor_points
    ]
    center = sum(point.upper_midi for point in base_points) / len(base_points)
    scale = rng.uniform(profile.range_scale_min, profile.range_scale_max)

    varied: list[TuneAnchorPoint] = []
    for index, point in enumerate(base_points):
        shifted = center + (point.upper_midi - center) * scale
        shifted += rng.randint(-profile.max_anchor_shift, profile.max_anchor_shift)

        if index > 0:
            prev = varied[-1].upper_midi
            delta = shifted - prev
            if abs(delta) > profile.max_step_jump:
                shifted = prev + (profile.max_step_jump if delta > 0 else -profile.max_step_jump)

        midi = int(round(max(profile.min_upper_midi, min(profile.max_upper_midi, shifted))))

        pos = point.pos
        if 0 < index < len(base_points) - 1:
            pos += rng.uniform(-profile.max_time_shift, profile.max_time_shift)
            pos = max(0.0, min(1.0, pos))
            pos = max(varied[-1].pos + 0.01, pos)

        varied.append(TuneAnchorPoint(pos=pos, upper_midi=midi))

    varied[-1] = TuneAnchorPoint(pos=1.0, upper_midi=varied[-1].upper_midi)
    varied = _enforce_contour_shape(varied, tune.contour, profile)

    varied_tune = CharacteristicTune(
        class_=tune.class_,
        contour=tune.contour,
        terminal=tune.terminal,
        range_=tune.range_,
        timing=tune.timing,
        anchor_points=varied,
        mood_cluster=tune.mood_cluster,
    )
    logger.info(
        "Generated tune variation for class=%s contour=%s with %d anchors",
        tune.class_,
        tune.contour,
        len(varied_tune.anchor_points),
    )
    return varied_tune


def generate_tune_variants(
    tune: CharacteristicTune,
    profile: TuneVariationProfile,
    count: int,
    *,
    seed: int | None = None,
) -> list[CharacteristicTune]:
    logger.info("Generating %d tune variants for class=%s", count, tune.class_)
    rng = random.Random(seed)
    return [vary_tune(tune, profile, seed=rng.randint(0, 10**9)) for _ in range(count)]


def _enforce_contour_shape(
    points: list[TuneAnchorPoint],
    contour: str,
    profile: TuneVariationProfile,
) -> list[TuneAnchorPoint]:
    if len(points) < 2:
        return points

    fixed = list(points)
    if contour == "rise" and fixed[-1].upper_midi <= fixed[0].upper_midi:
        fixed[-1] = TuneAnchorPoint(
            pos=fixed[-1].pos,
            upper_midi=min(profile.max_upper_midi, fixed[0].upper_midi + 1),
        )
    elif contour == "fall" and fixed[-1].upper_midi >= fixed[0].upper_midi:
        fixed[-1] = TuneAnchorPoint(
            pos=fixed[-1].pos,
            upper_midi=max(profile.min_upper_midi, fixed[0].upper_midi - 1),
        )
    elif contour == "rise-fall" and len(fixed) >= 3:
        peak_index = max(range(len(fixed)), key=lambda idx: fixed[idx].upper_midi)
        if peak_index == 0:
            fixed[1] = TuneAnchorPoint(
                pos=fixed[1].pos,
                upper_midi=min(profile.max_upper_midi, fixed[0].upper_midi + 2),
            )
        if peak_index == len(fixed) - 1:
            fixed[-2] = TuneAnchorPoint(
                pos=fixed[-2].pos,
                upper_midi=min(profile.max_upper_midi, fixed[-1].upper_midi + 2),
            )
    elif contour == "fall-rise" and len(fixed) >= 3:
        valley_index = min(range(len(fixed)), key=lambda idx: fixed[idx].upper_midi)
        if valley_index == 0:
            fixed[1] = TuneAnchorPoint(
                pos=fixed[1].pos,
                upper_midi=max(profile.min_upper_midi, fixed[0].upper_midi - 2),
            )
        if valley_index == len(fixed) - 1:
            fixed[-2] = TuneAnchorPoint(
                pos=fixed[-2].pos,
                upper_midi=max(profile.min_upper_midi, fixed[-1].upper_midi - 2),
            )

    return _limit_step_jumps(fixed, profile)


def _limit_step_jumps(
    points: list[TuneAnchorPoint], profile: TuneVariationProfile
) -> list[TuneAnchorPoint]:
    if not points:
        return points

    limited = [TuneAnchorPoint(pos=points[0].pos, upper_midi=points[0].upper_midi)]
    for point in points[1:]:
        prev = limited[-1].upper_midi
        midi = point.upper_midi
        delta = midi - prev
        if abs(delta) > profile.max_step_jump:
            midi = prev + (profile.max_step_jump if delta > 0 else -profile.max_step_jump)
        midi = max(profile.min_upper_midi, min(profile.max_upper_midi, midi))
        limited.append(TuneAnchorPoint(pos=point.pos, upper_midi=int(midi)))
    return limited
