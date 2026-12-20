"""Detect broad positive correlation and repeated sign changes along the lag axis."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.signal import find_peaks


@dataclass(frozen=True)
class PatternSettings:
    min_sample_fraction: float = 0.8
    red_min_r: float = 0.0
    min_period_sec: float = 0.25
    max_period_sec: float = 2.0
    min_periodic_r2: float = 0.5
    min_periodic_amplitude: float = 0.18
    min_extremum_r: float = 0.15
    half_period_tolerance: float = 0.30
    period_change_tolerance: float = 0.20
    phase_tolerance_deg: float = 45.0
    min_duration_sec: float = 0.0


@dataclass
class PeriodicColumns:
    period: np.ndarray
    amplitude: np.ndarray
    r2: np.ndarray
    phase: np.ndarray


def read_lag_grid(path: Path, shape: list[int]) -> tuple[np.ndarray, ...]:
    """Return times, lags, correlations, and counts with time along the first axis."""
    n_lags, n_times = shape
    columns = ["lag_sec", "window_center_sec", "correlation", "n_samples"]
    data = pd.read_csv(path, usecols=columns)
    if len(data) != n_times * n_lags:
        raise ValueError(f"CSV length does not match metadata shape in {path}")
    if not n_times:
        empty = np.empty((0, n_lags))
        return np.empty(0), np.empty(n_lags), empty, empty

    for sort in (False, True):
        if sort:
            data = data.sort_values(columns[:2])
        lags = data.lag_sec.to_numpy().reshape(n_lags, n_times)
        times = data.window_center_sec.to_numpy().reshape(n_lags, n_times)
        if (np.all(lags == lags[:, :1]) and np.all(times == times[0])
                and np.all(np.diff(lags[:, 0]) > 0) and np.all(np.diff(times[0]) > 0)
                and np.isfinite(lags).all() and np.isfinite(times).all()):
            return (times[0], lags[:, 0], data.correlation.to_numpy().reshape(shape).T,
                    data.n_samples.to_numpy().reshape(shape).T)
    raise ValueError(f"Lag/time grid has duplicate or missing coordinates in {path}")


def _has_alternating_extrema(curve: np.ndarray, delta_lag: float, period: float,
                             settings: PatternSettings) -> bool:
    peaks = find_peaks(curve, height=settings.min_extremum_r, prominence=0.15)[0]
    troughs = find_peaks(-curve, height=settings.min_extremum_r, prominence=0.15)[0]
    extrema = np.r_[peaks, troughs]
    signs = np.r_[np.ones(len(peaks)), -np.ones(len(troughs))]
    order = np.argsort(extrema)
    spacing = np.diff(extrema[order]) * delta_lag
    matching = ((np.diff(signs[order]) != 0)
                & (abs(spacing / (period / 2) - 1) <= settings.half_period_tolerance))
    # Four alternating extrema give two positive peaks and two negative troughs.
    return bool(np.any(matching[:-2] & matching[1:-1] & matching[2:]))


def periodic_columns(curves: np.ndarray, lags: np.ndarray, eligible: np.ndarray,
                     settings: PatternSettings) -> PeriodicColumns:
    """Estimate lag periodicity and the phase of the fitted positive peak."""
    result = PeriodicColumns(*(np.full(len(curves), np.nan) for _ in range(4)))
    if len(lags) < 4 or not eligible.any():
        return result
    delta_lag = np.diff(lags)
    if not np.allclose(delta_lag, delta_lag[0]):
        raise ValueError("The FFT requires equally spaced lag samples")
    step = delta_lag[0]
    shortest = max(settings.min_period_sec, 6 * step)
    longest = min(settings.max_period_sec, (lags[-1] - lags[0]) / 2)
    if shortest >= longest:
        return result
    candidates = np.flatnonzero(eligible)
    y = curves[candidates]
    both_signs = (y.max(axis=1) >= settings.min_extremum_r) & (y.min(axis=1) <= -settings.min_extremum_r)
    candidates, y = candidates[both_signs], y[both_signs]
    if not len(y):
        return result

    centered = y - y.mean(axis=1, keepdims=True)
    fft_size = next_fast_len(4 * len(lags), real=True)
    frequencies = rfftfreq(fft_size, step)
    band = np.flatnonzero((frequencies >= 1 / longest) & (frequencies <= 1 / shortest))
    if not len(band):
        return result
    power = np.abs(rfft(centered * np.hanning(len(lags)), fft_size, axis=1)) ** 2
    peaks = band[np.argmax(power[:, band], axis=1)]
    # Refine the location of a peak between FFT bins before fitting the original curve.
    row = np.arange(len(peaks))
    left, middle, right = np.log(np.maximum(
        [power[row, peaks - 1], power[row, peaks], power[row, peaks + 1]], 1e-30))
    curvature = left - 2 * middle + right
    shift = np.divide(0.5 * (left - right), curvature,
                      out=np.zeros_like(curvature), where=curvature < 0)
    frequency = (peaks + np.clip(shift, -0.5, 0.5)) * frequencies[1]
    periods = 1 / np.clip(frequency, 1 / longest, 1 / shortest)

    angle = 2 * np.pi * lags / periods[:, None]
    basis = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    basis -= basis.mean(axis=1, keepdims=True)
    coefficients = np.linalg.solve(
        np.einsum("nij,nik->njk", basis, basis),
        np.einsum("nij,ni->nj", basis, centered)[..., None],
    )[..., 0]
    fitted = np.einsum("nij,nj->ni", basis, coefficients)
    r2 = 1 - np.sum((centered - fitted) ** 2, axis=1) / np.sum(centered ** 2, axis=1)
    amplitude = np.hypot(coefficients[:, 0], coefficients[:, 1])
    phase = np.arctan2(coefficients[:, 1], coefficients[:, 0])
    passed = np.flatnonzero((r2 >= settings.min_periodic_r2) & (amplitude >= settings.min_periodic_amplitude))
    for index in passed:
        if _has_alternating_extrema(y[index], step, periods[index], settings):
            column = candidates[index]
            result.period[column] = periods[index]
            result.amplitude[column] = amplitude[index]
            result.r2[column] = r2[index]
            result.phase[column] = phase[index]
    return result


def detection_runs(mask: np.ndarray, times: np.ndarray, hop: float,
                   settings: PatternSettings, scene: np.ndarray,
                   periods: np.ndarray | None = None) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    breaks = ((np.diff(indices) != 1) | (np.diff(times[indices]) > hop * 1.01)
              | (scene[indices[:-1]] != scene[indices[1:]]))
    if periods is not None:
        breaks |= abs(np.diff(np.log(periods[indices]))) > np.log1p(settings.period_change_tolerance)
    return [run for run in np.split(indices, np.flatnonzero(breaks) + 1)
            if len(run) * hop + 1e-9 >= settings.min_duration_sec]


def phase_summary(phases: np.ndarray, period: float, hop: float, tolerance_deg: float) -> dict:
    mean_vector = np.mean(np.exp(1j * phases))
    mean_phase = np.angle(mean_vector) if abs(mean_vector) > 1e-8 else np.nan
    result = {
        "phase_mean_deg": np.degrees(mean_phase),
        "phase_peak_lag_mod_period_sec": period * mean_phase / (2 * np.pi),
        "phase_resultant_length": np.nan,
        "phase_stable_fraction": np.nan,
        "phase_stable_span_sec": np.nan,
    }
    if len(phases) < 2:
        return result
    result["phase_resultant_length"] = abs(mean_vector)
    if np.isfinite(mean_phase):
        offsets = np.angle(np.exp(1j * (phases - mean_phase)))
        stable = abs(offsets) <= np.radians(tolerance_deg)
        edges = np.flatnonzero(np.diff(np.r_[False, stable, False]))
        span = (edges[1::2] - edges[::2]).max(initial=0)
        result.update(phase_stable_fraction=stable.mean(), phase_stable_span_sec=span * hop)
    return result
