"""Join lag-pattern detections with the saved motion, scene, and audio tables."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .lag_patterns import (
    PatternSettings, detection_runs, periodic_columns, phase_summary, read_lag_grid,
)


BEAT_TARGETS = np.array([0.25, 0.5, 1, 2, 3, 4, 6, 8])
BEAT_TOLERANCE = 0.125
MOTION_TREND_THRESHOLD = 0.25
TIMELINE_PARTS = np.array(["opening", "middle", "ending"])


@dataclass
class BeatReference:
    bpm: float = np.nan
    method: str = "unavailable"
    beat_times: np.ndarray | None = None

    def at(self, time: float) -> tuple[float, str]:
        if self.beat_times is not None and self.beat_times[0] <= time <= self.beat_times[-1]:
            index = np.searchsorted(self.beat_times, time)
            nearby = np.diff(self.beat_times[max(0, index - 2):index + 3])
            local_bpm = 60 / np.median(nearby)
            if 0.8 * self.bpm <= local_bpm <= 1.2 * self.bpm:
                return float(local_bpm), "tracked_beats"
        return self.bpm, self.method


def read_beats(song: Path, fps: float, override_bpm: float | None) -> BeatReference:
    if override_bpm is not None:
        return BeatReference(override_bpm, "manual_bpm")
    path = song / "tables" / "audio_features.csv"
    if not path.exists():
        return BeatReference()
    audio = pd.read_csv(path, usecols=["frame_idx", "time_sec", "spectral_flux"])
    audio = audio.sort_values("frame_idx")
    if audio.empty:
        return BeatReference()
    grid = np.arange(audio.frame_idx.iloc[0], audio.frame_idx.iloc[-1] + 1)
    aligned = audio.drop_duplicates("frame_idx").set_index("frame_idx").reindex(grid)
    if (aligned.spectral_flux.fillna(0) > 0).sum() < 4:
        return BeatReference()

    import librosa

    from .periodic_synchrony import estimate_tempo_bpm

    bpm = estimate_tempo_bpm(aligned.reset_index(names="frame_idx"), fps, {})
    _, frames = librosa.beat.beat_track(
        onset_envelope=aligned.spectral_flux.fillna(0).to_numpy(),
        sr=fps, hop_length=1, bpm=bpm,
    )
    times = audio.time_sec.iloc[0] + frames / fps if len(frames) >= 4 else None
    return BeatReference(bpm, "song_estimate", times)


def beat_class(period_beats: float) -> str:
    if not np.isfinite(period_beats):
        return "unavailable"
    index = np.argmin(abs(np.log(period_beats / BEAT_TARGETS)))
    target = BEAT_TARGETS[index]
    return f"{target:g}" if abs(period_beats / target - 1) <= BEAT_TOLERANCE else "other"


@dataclass
class MotionContext:
    speed: np.ndarray
    trend: np.ndarray
    level: np.ndarray
    vertical_share: np.ndarray
    scene: np.ndarray
    epoch: np.ndarray


def read_motion(song: Path) -> pd.DataFrame:
    path = song / "tables" / "motion_features.csv"
    columns = ["frame_idx", "camera", "performer", "feature", "speed_norm_s",
               "x_smoothed", "y_smoothed", "scene_id", "identity_epoch"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    motion = pd.read_csv(path, usecols=lambda name: name in columns)
    return motion.loc[motion.feature.eq("upper_body")].reindex(columns=columns)


def motion_context(track: pd.DataFrame, starts: np.ndarray, window: int,
                   min_sample_fraction: float) -> MotionContext:
    if track.empty:
        return MotionContext(np.full(len(starts), np.nan), np.full(len(starts), np.nan),
                             np.full(len(starts), "unknown"), np.full(len(starts), np.nan),
                             np.full(len(starts), -1),
                             np.full(len(starts), -1))
    begin = min(int(track.frame_idx.min()), int(starts.min()))
    end = max(int(track.frame_idx.max()) + 1, int(starts.max()) + window)
    aligned = track.drop_duplicates("frame_idx").set_index("frame_idx").reindex(np.arange(begin, end))
    speed = aligned.speed_norm_s.to_numpy(dtype=float)
    scene = aligned.scene_id.fillna(-1).to_numpy(dtype=int)
    epoch = aligned.identity_epoch.fillna(-1).to_numpy(dtype=int)
    valid = np.isfinite(speed)
    total = np.r_[0., np.cumsum(np.where(valid, speed, 0.))]
    counts = np.r_[0, np.cumsum(valid)]

    def means(indices, length):
        n = counts[indices + length] - counts[indices]
        return np.divide(total[indices + length] - total[indices], n,
                         out=np.full(len(indices), np.nan), where=n >= np.ceil(length * min_sample_fraction))

    indices = np.arange(len(speed) - window + 1)
    means_all = means(indices, window)
    # Keep the reference distribution within scenes and tracking epochs as well.
    segments = np.cumsum(np.r_[True, (np.diff(scene) != 0) | (np.diff(epoch) != 0)])
    means_all[segments[:len(indices)] != segments[window - 1:]] = np.nan
    indices = starts - begin
    window_speed = means_all[indices]
    level = np.full(len(indices), "unknown", dtype=object)
    trend = np.full(len(indices), np.nan)
    baseline = means_all[np.isfinite(means_all)]
    if len(baseline):
        low, center, high = np.quantile(baseline, [0.25, 0.5, 0.75])
        level[np.isfinite(window_speed)] = "typical"
        level[window_speed < low] = "low"
        level[window_speed > high] = "high"
        quarter = max(window // 4, 1)
        early = means(indices, quarter)
        late = means(indices + window - quarter, quarter)
        trend = (late - early) / np.maximum(np.maximum(window_speed, center), 1e-12)
    middle = indices + window // 2
    displacement = np.abs(np.diff(aligned[["x_smoothed", "y_smoothed"]].to_numpy(dtype=float), axis=0))
    displacement[~valid[1:] | ~valid[:-1]] = np.nan
    shifts = np.where(np.isfinite(displacement), displacement, 0.)
    cumulative = np.vstack([np.zeros(2), np.cumsum(shifts, axis=0)])
    movement = cumulative[indices + window - 1] - cumulative[indices]
    total_movement = movement.sum(axis=1)
    vertical_share = np.divide(movement[:, 1], total_movement, out=np.full(len(indices), np.nan),
                               where=(total_movement > 0) & np.isfinite(window_speed))
    return MotionContext(window_speed, trend, level, vertical_share, scene[middle], epoch[middle])


def motion_labels(a: MotionContext, b: MotionContext) -> np.ndarray:
    both_known = (a.level != "unknown") & (b.level != "unknown")
    up_a, up_b = a.trend >= MOTION_TREND_THRESHOLD, b.trend >= MOTION_TREND_THRESHOLD
    down_a, down_b = a.trend <= -MOTION_TREND_THRESHOLD, b.trend <= -MOTION_TREND_THRESHOLD
    return np.select(
        [~both_known, up_a & up_b, down_a & down_b, (up_a & down_b) | (down_a & up_b),
         (a.level == "high") & (b.level == "high"), (a.level == "low") & (b.level == "low")],
        ["unknown", "both_speed_up", "both_slow_down", "opposite_speed_trends",
         "both_high_speed", "both_low_speed"],
        default="other_motion",
    )


def _timing_summary(episodes: list[dict], eligible_duration: float) -> dict:
    red = [row for row in episodes if row["pattern"] == "red"]
    periodic = [row for row in episodes if row["pattern"] == "periodic"]
    durations = [row["duration_sec"] for row in periodic]
    stable_spans = [row["phase_stable_span_sec"] for row in periodic
                    if np.isfinite(row["phase_stable_span_sec"])]
    stable_phase = [row["phase_resultant_length"] for row in periodic
                    if np.isfinite(row["phase_resultant_length"])]
    red_duration = sum(row["duration_sec"] for row in red)
    periodic_duration = sum(durations)
    known_periods = [row for row in periodic if row["beat_class"] != "unavailable"]
    known_beat_duration = sum(row["duration_sec"] for row in known_periods)
    return {
        "red_intervals": len(red), "red_sec": red_duration,
        "red_fraction": red_duration / eligible_duration if eligible_duration else np.nan,
        "periodic_intervals": len(periodic), "periodic_sec": periodic_duration,
        "periodic_fraction": periodic_duration / eligible_duration if eligible_duration else np.nan,
        "periodic_sec_with_beat_estimate": known_beat_duration,
        "median_period_sec": np.median([row["period_sec"] for row in periodic]) if periodic else np.nan,
        "median_period_beats": np.median([row["period_beats"] for row in known_periods]) if known_periods else np.nan,
        "median_periodic_duration_sec": np.median(durations) if durations else np.nan,
        "max_periodic_duration_sec": max(durations, default=np.nan),
        "median_phase_resultant_length": np.median(stable_phase) if stable_phase else np.nan,
        "median_phase_stable_span_sec": np.median(stable_spans) if stable_spans else np.nan,
        "max_phase_stable_span_sec": max(stable_spans, default=np.nan),
    }


def _finite_mean(values: np.ndarray) -> float:
    return np.nanmean(values) if np.isfinite(values).any() else np.nan


def analyze_song(song: Path, settings: PatternSettings, override_bpm: float | None = None) -> dict:
    directory = song / "time_lag_correlation"
    meta = json.loads((directory / "metadata.json").read_text())
    fps, window = meta["fps"], meta["window_frames"]
    hop = meta["hop_frames"] / fps
    first_sec, last_sec = meta["analysis_start_sec"], meta["analysis_end_sec"]
    audio = read_beats(song, fps, override_bpm)
    pairs, episodes, contexts = [], [], []
    motion = read_motion(song) if any(pair["status"] == "ok" for pair in meta["pairs"]) else pd.DataFrame()
    cameras = meta["cameras"]
    tracks = ({key: part for key, part in motion.groupby(["performer", "camera"])}
              if not motion.empty else {})
    song_id = song.name

    for pair in meta["pairs"]:
        a, b = pair["performer_a"], pair["performer_b"]
        pair_id = {"song_id": song_id, "performer_a": a, "performer_b": b}
        n_times = pair["shape"][1]
        detected = []
        eligible = np.zeros(n_times, dtype=bool)
        if pair["status"] == "ok" and n_times:
            times, lags, r, n_samples = read_lag_grid(directory / pair["csv"], pair["shape"])
            minimum = max(meta["minimum_valid_pairs"], np.ceil(settings.min_sample_fraction * window))
            eligible = np.isfinite(r).all(axis=1) & (n_samples >= minimum).all(axis=1)
        if eligible.any():
            starts = np.rint(times * fps - window / 2).astype(int)
            a_context, b_context = [
                motion_context(tracks.get((who, cameras[who]), pd.DataFrame()), starts, window,
                               settings.min_sample_fraction) for who in (a, b)
            ]
            labels = motion_labels(a_context, b_context)
            third = np.clip(((times - first_sec) / (last_sec - first_sec) * 3).astype(int), 0, 2)
            timeline = TIMELINE_PARTS[third]
            scenes = np.c_[a_context.scene, b_context.scene, a_context.epoch, b_context.epoch]
            _, scene_keys = np.unique(scenes, axis=0, return_inverse=True)
            periodic = periodic_columns(r, lags, eligible, settings)
            masks = {
                "red": (eligible & (r > settings.red_min_r).all(axis=1), None),
                "periodic": (np.isfinite(periodic.period), periodic.period),
            }
            retained = {}
            for pattern, (mask, periods) in masks.items():
                retained[pattern] = np.zeros(n_times, dtype=bool)
                for run in detection_runs(mask, times, hop, settings, scene_keys, periods):
                    retained[pattern][run] = True
                    begin, end = run[0], run[-1]
                    measure = r[run]
                    midpoint = (times[begin] + times[end]) / 2
                    middle = run[len(run) // 2]
                    values, counts = np.unique(labels[run], return_counts=True)
                    dominant = counts.argmax()
                    entry = {
                        **pair_id, "pattern": pattern,
                        "start_sec": times[begin] - hop / 2, "end_sec": times[end] + hop / 2,
                        "duration_sec": len(run) * hop, "n_windows": len(run),
                        "first_center_sec": times[begin], "last_center_sec": times[end],
                        "source_a_start_sec": starts[begin] / fps,
                        "source_a_end_sec": (starts[end] + window) / fps,
                        "timeline_third": timeline[middle], "scene_a": a_context.scene[middle],
                        "scene_b": b_context.scene[middle], "identity_epoch_a": a_context.epoch[middle],
                        "identity_epoch_b": b_context.epoch[middle], "motion_context": values[dominant],
                        "motion_context_fraction": counts[dominant] / len(run),
                        "mean_r": measure.mean(), "min_r": measure.min(), "max_r": measure.max(),
                        "min_n_samples": int(n_samples[run].min()),
                        "source_heatmap": str(directory / pair["png"]),
                    }
                    for name, context in (("a", a_context), ("b", b_context)):
                        entry[f"mean_speed_{name}"] = _finite_mean(context.speed[run])
                        entry[f"mean_speed_trend_{name}"] = _finite_mean(context.trend[run])
                        entry[f"vertical_displacement_share_{name}"] = _finite_mean(context.vertical_share[run])
                    if periods is not None:
                        period = np.median(periods[run])
                        bpm, source = audio.at(midpoint)
                        beats = period * bpm / 60
                        entry.update(
                            period_sec=period, period_iqr_sec=np.diff(np.quantile(periods[run], [0.25, 0.75]))[0],
                            mean_periodic_amplitude=periodic.amplitude[run].mean(), mean_periodic_r2=periodic.r2[run].mean(),
                            bpm=bpm, bpm_source=source, period_beats=beats, beat_class=beat_class(beats),
                        )
                        entry.update(phase_summary(periodic.phase[run], period, hop, settings.phase_tolerance_deg))
                    detected.append(entry)

            exposure = pd.DataFrame({
                "scene_a": a_context.scene[eligible], "scene_b": b_context.scene[eligible],
                "timeline_third": timeline[eligible], "motion_context": labels[eligible],
                "red": retained["red"][eligible], "periodic": retained["periodic"][eligible],
            })
            group_cols = ["scene_a", "scene_b", "timeline_third", "motion_context"]
            for keys, group in exposure.groupby(group_cols, sort=False):
                contexts.append({
                    **pair_id, **dict(zip(group_cols, keys)), "eligible_windows": len(group),
                    "eligible_sec": len(group) * hop, "red_sec": group.red.sum() * hop,
                    "red_fraction": group.red.mean(), "periodic_sec": group.periodic.sum() * hop,
                    "periodic_fraction": group.periodic.mean(),
                })
        n_eligible = int(eligible.sum())
        eligible_duration = n_eligible * hop
        pairs.append({
            **pair_id, "source_status": pair["status"], "source_windows": n_times,
            "eligible_windows": n_eligible, "eligible_sec": eligible_duration,
            "eligible_fraction": n_eligible / n_times if n_times else np.nan,
            "source_heatmap": str(directory / pair["png"]), "source_csv": str(directory / pair["csv"]),
            **_timing_summary(detected, eligible_duration),
        })
        episodes.extend(detected)

    eligible_duration = sum(pair["eligible_sec"] for pair in pairs)
    inputs = sorted((song / "input").glob("*.mp4"))
    overlays = sorted((song / "overlays").glob("*.mp4"))
    manifest = song / "manifest.json"
    overlay_start = json.loads(manifest.read_text()).get("first_time_sec") if manifest.exists() else None
    for episode in episodes:
        episode["source_video"] = str(inputs[0]) if len(inputs) == 1 else ""
        episode["tracking_video"] = str(overlays[0]) if len(overlays) == 1 else ""
        episode["tracking_video_zero_sec"] = overlay_start
    song_info = {
        "song_id": song_id, "analysis_start_sec": first_sec, "analysis_end_sec": last_sec,
        "window_sec": window / fps, "hop_sec": hop, "bpm": audio.bpm, "bpm_source": audio.method,
        "tracked_beats": 0 if audio.beat_times is None else len(audio.beat_times),
        "source_pairs": len(pairs), "eligible_pairs": sum(pair["eligible_windows"] > 0 for pair in pairs),
        "source_windows": sum(pair["source_windows"] for pair in pairs),
        "eligible_windows": sum(pair["eligible_windows"] for pair in pairs),
        "eligible_pair_sec": eligible_duration, **_timing_summary(episodes, eligible_duration),
    }
    return {"song": song_info, "pairs": pairs, "episodes": episodes, "contexts": contexts}
