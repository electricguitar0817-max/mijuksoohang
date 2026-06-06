"""개인 망각곡선 계산에 사용하는 순수 수학 함수 모음."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ReviewChange:
    """한 복습 시점에서의 기억도 변화."""

    time: float
    before: float
    after: float
    increase: float


def calculate_s_values(
    initial_memory: float, times: Iterable[float], scores: Iterable[float]
) -> np.ndarray:
    """각 측정값으로부터 S=-ln(R/k)/t를 계산한다."""
    time_array = np.asarray(list(times), dtype=float)
    score_array = np.asarray(list(scores), dtype=float)
    return -np.log(score_array / initial_memory) / time_array


def memory_without_review(
    times: np.ndarray | float, initial_memory: float, forgetting_rate: float
) -> np.ndarray:
    """복습이 없을 때의 기억도 R(t)=k*exp(-S*t)."""
    return initial_memory * np.exp(-forgetting_rate * np.asarray(times, dtype=float))


def apply_reviews(
    times: np.ndarray,
    initial_memory: float,
    forgetting_rate: float,
    review_times: Iterable[float],
    review_weight: float,
) -> np.ndarray:
    """각 시점의 복습을 순서대로 반영한 기억도를 계산한다."""
    time_array = np.asarray(times, dtype=float)
    values = np.empty_like(time_array)
    sorted_reviews = sorted(float(review) for review in review_times)

    for index, target_time in np.ndenumerate(time_array):
        current_memory = float(initial_memory)
        previous_time = 0.0

        for review_time in sorted_reviews:
            if review_time > target_time:
                break
            current_memory *= np.exp(-forgetting_rate * (review_time - previous_time))
            current_memory += review_weight * (100.0 - current_memory)
            previous_time = review_time

        current_memory *= np.exp(-forgetting_rate * (target_time - previous_time))
        values[index] = current_memory

    return values


def calculate_review_changes(
    initial_memory: float,
    forgetting_rate: float,
    review_times: Iterable[float],
    review_weight: float,
) -> list[ReviewChange]:
    """각 복습 직전과 직후의 기억도를 계산한다."""
    changes: list[ReviewChange] = []
    current_memory = float(initial_memory)
    previous_time = 0.0

    for review_time in sorted(float(review) for review in review_times):
        before = current_memory * np.exp(-forgetting_rate * (review_time - previous_time))
        after = before + review_weight * (100.0 - before)
        changes.append(
            ReviewChange(
                time=review_time,
                before=float(before),
                after=float(after),
                increase=float(after - before),
            )
        )
        current_memory = after
        previous_time = review_time

    return changes


def make_review_curve_path(
    end_time: float,
    initial_memory: float,
    forgetting_rate: float,
    review_times: Iterable[float],
    review_weight: float,
    points_per_segment: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """복습 순간의 수직 상승까지 보이도록 중복 x값을 포함한 그래프 경로를 만든다."""
    path_times: list[float] = []
    path_values: list[float] = []
    current_memory = float(initial_memory)
    segment_start = 0.0

    for segment_end in sorted(float(r) for r in review_times):
        segment_times = np.linspace(segment_start, segment_end, points_per_segment)
        segment_values = current_memory * np.exp(
            -forgetting_rate * (segment_times - segment_start)
        )

        if path_times:
            segment_times = segment_times[1:]
            segment_values = segment_values[1:]

        path_times.extend(segment_times.tolist())
        path_values.extend(segment_values.tolist())

        before = float(current_memory * np.exp(-forgetting_rate * (segment_end - segment_start)))
        after = before + review_weight * (100.0 - before)
        # 같은 x값을 한 번 더 추가하면 그래프에 수직 상승선이 나타난다.
        path_times.append(segment_end)
        path_values.append(after)
        current_memory = after
        segment_start = segment_end

    if segment_start < end_time:
        segment_times = np.linspace(segment_start, end_time, points_per_segment)
        segment_values = current_memory * np.exp(
            -forgetting_rate * (segment_times - segment_start)
        )
        if path_times:
            segment_times = segment_times[1:]
            segment_values = segment_values[1:]
        path_times.extend(segment_times.tolist())
        path_values.extend(segment_values.tolist())

    return np.asarray(path_times), np.asarray(path_values)


def total_retention(
    end_time: float,
    initial_memory: float,
    forgetting_rate: float,
    review_times: Iterable[float],
    review_weight: float,
) -> float:
    """구간별 지수함수를 적분하여 0~T 총 기억 유지량을 계산한다."""
    total = 0.0
    current_memory = float(initial_memory)
    segment_start = 0.0

    for segment_end in [*sorted(float(r) for r in review_times), float(end_time)]:
        duration = segment_end - segment_start
        if np.isclose(forgetting_rate, 0.0):
            total += current_memory * duration
        else:
            total += current_memory * (1.0 - np.exp(-forgetting_rate * duration)) / forgetting_rate

        if segment_end < end_time:
            before = current_memory * np.exp(-forgetting_rate * duration)
            current_memory = before + review_weight * (100.0 - before)
            segment_start = segment_end

    return float(total)
