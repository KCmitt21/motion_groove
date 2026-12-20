"""Plot sliding-window Pearson correlations from saved upper-body speeds."""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from musician_interaction.features import performer_cross_correlations


def sliding_correlations(guitar, bass, window_frames, hop_frames, max_lag_frames,
                         min_samples=20, first_scenes=None, second_scenes=None):
    if len(guitar) != len(bass):
        raise ValueError("Signals must have the same frame grid")
    if window_frames < min_samples or hop_frames < 1 or max_lag_frames < 0:
        raise ValueError("Invalid sliding window, hop, or lag")
    starts = np.arange(0, len(guitar) - window_frames + 1, hop_frames)
    lags = np.arange(-max_lag_frames, max_lag_frames + 1)
    correlations = np.full((len(lags), len(starts)), np.nan)
    counts = np.zeros(correlations.shape, dtype=int)
    for column, start in enumerate(starts):
        first = guitar[start:start + window_frames]
        for row, lag in enumerate(lags):
            shifted = start + lag
            # Keep both complete windows within the requested segment.
            if shifted < 0 or shifted + window_frames > len(bass):
                continue
            second = bass[shifted:shifted + window_frames]
            if first_scenes is not None and second_scenes is not None:
                scene_a = first_scenes[start:start + window_frames]
                scene_b = second_scenes[shifted:shifted + window_frames]
                # Entire windows must stay in one common scene / manual identity segment.
                if (not np.isfinite(scene_a).all() or not np.isfinite(scene_b).all()
                        or not np.all(scene_a == scene_a[0]) or not np.all(scene_b == scene_a[0])):
                    continue
            valid = np.isfinite(first) & np.isfinite(second)
            counts[row, column] = valid.sum()
            if valid.sum() < min_samples:
                continue
            a, b = first[valid], second[valid]
            if np.std(a) > 0 and np.std(b) > 0:
                correlations[row, column] = np.corrcoef(a, b)[0, 1]
    return starts, lags, correlations, counts


def normalized_axis_speeds(aligned: pd.DataFrame) -> np.ndarray:
    """Resolve the saved normalized speed into absolute x/y components."""
    smoothed = ["x_smoothed", "y_smoothed"]
    coordinates = smoothed if set(smoothed).issubset(aligned) else ["x", "y"]
    displacement = aligned.reindex(columns=coordinates).diff().abs()
    for segment in ("scene_id", "identity_epoch"):
        if segment in aligned:
            displacement = displacement.mask(aligned[segment].ne(aligned[segment].shift()))
    components = displacement.to_numpy(dtype=float)
    distance = np.hypot(components[:, 0], components[:, 1])
    speed = aligned.speed_norm_s.to_numpy(dtype=float)
    factor = np.divide(speed, distance, out=np.full_like(distance, np.nan),
                       where=np.isfinite(speed) & np.isfinite(distance) & (distance > 0))
    axis_speeds = components * factor[:, None]
    axis_speeds[(distance == 0) & (speed == 0)] = 0
    return axis_speeds


def centered_speed(axis_speeds: np.ndarray) -> np.ndarray:
    """Subtract the performer's mean 2D speed over the plotted interval."""
    speed = np.hypot(axis_speeds[:, 0], axis_speeds[:, 1])
    valid = np.isfinite(speed)
    speed[~valid] = np.nan
    if valid.any():
        speed[valid] -= speed[valid].mean()
    return speed


def save_correlation_figure(path, times, lag_seconds, correlations, *, frame_times, axis_speeds,
                            performers, title, lag_label, time_limits, time_half_step, lag_half_step,
                            boundary_times):
    fig = plt.figure(figsize=(14, 8.8))
    grid = fig.add_gridspec(3, 2, height_ratios=(3.5, 1.4, 1.4), width_ratios=(1, .025),
                           left=.085, right=.925, bottom=.115, top=.89, hspace=.44, wspace=.05)
    heatmap = fig.add_subplot(grid[0, 0])
    speed_axes = [fig.add_subplot(grid[row, 0], sharex=heatmap) for row in (1, 2)]
    colorbar = fig.add_subplot(grid[0, 1])
    lag_limits = (lag_seconds[0] - lag_half_step, lag_seconds[-1] + lag_half_step)
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd")
    if len(times):
        time_edges = np.r_[times - time_half_step, times[-1] + time_half_step]
        lag_edges = np.r_[lag_seconds - lag_half_step, lag_limits[1]]
        mesh = heatmap.pcolormesh(time_edges, lag_edges, np.ma.masked_invalid(correlations),
                                  shading="flat", cmap=cmap, vmin=-1, vmax=1)
    else:
        mesh = heatmap.imshow(np.full((1, 1), np.nan), extent=(*time_limits, *lag_limits),
                              origin="lower", aspect="auto", cmap=cmap, vmin=-1, vmax=1)
        heatmap.text(.5, .5, "Interval shorter than correlation window", transform=heatmap.transAxes,
                     ha="center", va="center")
    heatmap.set(title=title, ylabel=lag_label, ylim=lag_limits, xlim=time_limits)
    fig.colorbar(mesh, cax=colorbar, label="Total speed correlation (r)")
    for ax, role, speeds, color in zip(speed_axes, performers, axis_speeds, ("#2468a2", "#ba5028")):
        deviation = centered_speed(speeds)
        ax.plot(frame_times, deviation, color=color, linewidth=.85, alpha=.85)
        ax.set(title=role, ylabel="Speed − mean (1/s)")
        ax.axhline(0, color="black", linewidth=.6, alpha=.6)
        ax.grid(alpha=.2)
        if not np.isfinite(deviation).any():
            ax.text(.5, .5, "No valid speed samples", transform=ax.transAxes, ha="center", va="center")
    heatmap.axhline(0, color="black", linewidth=.6, alpha=.7)
    for ax in (heatmap, *speed_axes):
        for boundary in boundary_times:
            if time_limits[0] < boundary < time_limits[1]:
                ax.axvline(boundary, color="black", linestyle="--", linewidth=1.2)
    for ax in (heatmap, speed_axes[0]):
        ax.tick_params(labelbottom=False)
    speed_axes[1].set_xlabel("Original video time (s)")
    fig.text(.5, .023, "Gray cells: unavailable correlation. Line gaps: unavailable speed samples.",
             ha="center", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_pipeline_results(folder: Path, window_seconds: float, hop_seconds: float,
                          max_lag_seconds: float | None = None, boundary_times=()) -> list[Path]:
    """Plot every configured pair from run_upper_body output, without pose inference."""
    import yaml

    fps = 30000 / 1001
    source = folder / "tables" / "motion_features.csv"
    motion = pd.read_csv(source)
    upper = motion[motion.feature.eq("upper_body")]
    if upper.empty:
        raise ValueError(f"No upper-body samples in {source}")
    config_path = folder / "analysis_config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    section = config.get("analysis", {}).get("performer_cross_correlation", {})
    cameras = section.get("cameras", {})
    roles = section.get("performers") or list(cameras)
    if not section.get("performers") and set(cameras) == {"guitarist", "bassist"}:
        roles = ["guitarist", "bassist"]  # match the original two-performer lag convention
    if not roles:
        roles = list(upper.performer.unique())
        for role in roles:
            available = upper.loc[upper.performer.eq(role), "camera"].unique()
            if len(available) != 1:
                raise ValueError(f"Multiple cameras for {role}: specify analysis_config.yaml")
            cameras[role] = str(available[0])
    if not roles or len(set(roles)) != len(roles) or set(roles) != set(cameras):
        raise ValueError("Distinct roles and one camera per role are required")
    max_lag_seconds = (float(config.get("analysis", {}).get("max_lag_sec", 2.))
                       if max_lag_seconds is None else max_lag_seconds)
    if (not all(np.isfinite(value) for value in (window_seconds, hop_seconds, max_lag_seconds))
            or min(window_seconds, hop_seconds) <= 0 or max_lag_seconds < 0):
        raise ValueError("Window/hop must be positive; maximum lag must be nonnegative")
    window, hop = int(round(window_seconds * fps)), int(round(hop_seconds * fps))
    if window < 20 or hop < 1:
        raise ValueError("Window must contain at least 20 frames; hop at least one frame")
    maximum_lag = int(round(max_lag_seconds * fps))
    frames = np.arange(int(upper.frame_idx.min()), int(upper.frame_idx.max()) + 1)
    metadata_path = folder / "input_metadata.json"
    input_metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    start_sec = float(input_metadata.get("analysis_start_sec", frames[0] / fps))
    end_sec = float(input_metadata.get("analysis_end_sec", (frames[-1] + 1) / fps))
    signals, scenes, axis_speeds = {}, {}, {}
    for role in roles:
        values = upper[upper.performer.eq(role) & upper.camera.eq(cameras[role])]
        aligned = values.drop_duplicates("frame_idx").set_index("frame_idx").reindex(frames)
        signals[role] = aligned.speed_norm_s.to_numpy(dtype=float)
        scenes[role] = aligned.get("scene_id", pd.Series(0., index=frames)).to_numpy(dtype=float)
        axis_speeds[role] = normalized_axis_speeds(aligned)
    output = folder / "time_lag_correlation"
    output.mkdir(parents=True, exist_ok=True)
    paths, pairs = [], []
    for first, second in combinations(roles, 2):
        starts, lags, corr, counts = sliding_correlations(
            signals[first], signals[second], window, hop, maximum_lag,
            first_scenes=scenes[first], second_scenes=scenes[second])
        times = (frames[starts] + window / 2) / fps
        lag_seconds = lags / fps
        stem = f"{quote(first, safe='')}__{quote(second, safe='')}_time_lag_correlation"
        png_path, csv_path = output / f"{stem}.png", output / f"{stem}.csv"
        save_correlation_figure(
            png_path, times, lag_seconds, corr, frame_times=frames / fps,
            axis_speeds=(axis_speeds[first], axis_speeds[second]), performers=(first, second),
            title=f"{first} / {second}: sliding Pearson correlation\n"
                  f"window {window / fps:.3f} s, step {hop / fps:.3f} s",
            lag_label=f"Lag (s), positive = {second} follows {first}",
            time_limits=(start_sec, end_sec), time_half_step=hop / (2 * fps), lag_half_step=.5 / fps,
            boundary_times=boundary_times)
        pd.DataFrame({
            "performer_a": first, "performer_b": second,
            "window_center_sec": np.tile(times, len(lags)),
            "first_window_start_sec": np.tile(frames[starts] / fps, len(lags)),
            "second_window_start_sec": (np.tile(frames[starts], len(lags))
                                         + np.repeat(lags, len(times))) / fps,
            "lag_sec": np.repeat(lag_seconds, len(times)), "correlation": corr.ravel(),
            "n_samples": counts.ravel(),
        }).to_csv(csv_path, index=False)
        status = "ok" if np.isfinite(corr).any() else "insufficient_data"
        pairs.append({"performer_a": first, "performer_b": second, "status": status,
                      "shape": list(corr.shape), "valid_cells": int(np.isfinite(corr).sum()),
                      "png": png_path.name, "csv": csv_path.name})
        paths.append(png_path)
        print(f"{first} / {second}: {status}, {pairs[-1]['valid_cells']} valid cells")
    metadata = {"source": str(source.resolve()), "fps": fps, "speed_column": "speed_norm_s",
                "status": "completed" if len(roles) >= 2 else "no_pairs_single_performer",
                "cameras": cameras, "pairs": pairs, "analysis_start_sec": start_sec,
                "analysis_end_sec": end_sec, "window_frames": window, "hop_frames": hop,
                "actual_window_sec": window / fps, "actual_hop_sec": hop / fps,
                "maximum_lag_sec": maximum_lag / fps, "minimum_valid_pairs": 20,
                "definition": "Pearson(A[t:t+window], B[t+lag:t+lag+window])",
                "time_axis": "original video time; performer_a window center",
                "boundary_policy": "Both complete windows inside interval and same scene/manual identity segment",
                "color_limits": [-1, 1], "significance_test": "none"}
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=Path("out/mvp_gpu/correlation_segments_close_robust"))
    parser.add_argument("--bpm", type=float, default=180.)
    parser.add_argument("--window-beats", type=float, default=16.)
    parser.add_argument("--hop-beats", type=float, default=.5)
    parser.add_argument("--window-seconds", type=float, help="Override beat-based window length")
    parser.add_argument("--hop-seconds", type=float, help="Override beat-based hop length")
    parser.add_argument("--max-lag-seconds", type=float, help="Maximum lag; pipeline default from config")
    parser.add_argument("--boundary-times", type=float, nargs="*", default=[],
                        help="Video times (seconds) marked with vertical dashed lines")
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.bpm, args.window_beats, args.hop_beats)):
        parser.error("BPM and window/hop beats must be positive")
    fps = 30000 / 1001
    window_seconds = 60 / args.bpm * args.window_beats if args.window_seconds is None else args.window_seconds
    hop_seconds = 60 / args.bpm * args.hop_beats if args.hop_seconds is None else args.hop_seconds
    if not all(np.isfinite(v) and v > 0 for v in (window_seconds, hop_seconds)):
        parser.error("Window/hop seconds must be positive and finite")
    if args.max_lag_seconds is not None and (not np.isfinite(args.max_lag_seconds) or args.max_lag_seconds < 0):
        parser.error("Maximum lag must be nonnegative and finite")
    if (args.input_dir / "tables" / "motion_features.csv").exists():
        try:
            plot_pipeline_results(args.input_dir, window_seconds, hop_seconds, args.max_lag_seconds, args.boundary_times)
        except ValueError as exc:
            parser.error(str(exc))
        return
    window = int(round(window_seconds * fps))
    hop = int(round(hop_seconds * fps))
    if window < 20 or hop < 1:
        parser.error("Window must contain at least 20 frames; hop at least one frame")
    folder = args.input_dir
    source = folder / "upper_body_motion_robust.csv"
    motion = pd.read_csv(source)
    summary = pd.read_csv(folder / "summary.csv")
    cameras = {"guitarist": "cam_guitar_close", "bassist": "cam_bass_close"}
    maximum_lag = int(round((2. if args.max_lag_seconds is None else args.max_lag_seconds) * fps))
    output = folder / "time_lag_correlation"
    output.mkdir(exist_ok=True)
    intervals = [("full", "Full recording", float(motion.time_sec.min()),
                  float(motion.time_sec.max()) + 1 / fps)]
    for item in summary.to_dict("records"):
        segment = motion[motion.time_sec.ge(item["start_sec"])
                         & motion.time_sec.lt(item["end_sec"])]
        original = performer_cross_correlations(segment, fps, 2., {"cameras": cameras})
        peak = original.loc[original.correlation.abs().idxmax()]
        if not (np.isclose(peak.correlation, item["correlation"], atol=1e-12)
                and np.isclose(peak.lag_sec, item["lag_sec"], atol=1e-12)
                and int(peak.n_samples) == int(item["n_samples"])):
            raise ValueError(f"Source does not reproduce diagnostic: {item['interval']}")
        stem = Path(item["diagnostic_figure"]).stem.removesuffix("_diagnostic")
        intervals.append((stem, item["interval"], item["start_sec"], item["end_sec"]))
    upper = motion[motion.feature.eq("upper_body")]
    for stem, label, start_sec, end_sec in intervals:
        selected = upper[upper.time_sec.ge(start_sec) & upper.time_sec.lt(end_sec)]
        frames = np.arange(int(selected.frame_idx.min()), int(selected.frame_idx.max()) + 1)
        # Include the preceding frame to resolve the speed at the first sample of the interval.
        frames_with_previous = np.r_[frames[0] - 1, frames]
        selected = pd.concat([upper[upper.frame_idx.eq(frames[0] - 1)], selected])
        signals, axis_speeds = [], []
        for performer, camera in cameras.items():
            values = selected[selected.performer.eq(performer) & selected.camera.eq(camera)]
            aligned = values.drop_duplicates("frame_idx").set_index("frame_idx").reindex(frames_with_previous)
            signals.append(aligned.speed_norm_s.iloc[1:].to_numpy(dtype=float))
            axis_speeds.append(normalized_axis_speeds(aligned)[1:])
        starts, lags, corr, counts = sliding_correlations(
            *signals, window, hop, maximum_lag)
        times = (frames[starts] + window / 2) / fps
        lag_seconds = lags / fps
        save_correlation_figure(
            output / f"{stem}_time_lag_correlation.png", times, lag_seconds, corr,
            frame_times=frames / fps, axis_speeds=axis_speeds, performers=tuple(cameras),
            title=f"Time-lag correlation: {label}\nwindow {window / fps:.3f} s, step {hop / fps:.3f} s",
            lag_label="Lag (s), positive = bassist follows guitarist",
            time_limits=(start_sec, end_sec), time_half_step=hop / (2 * fps), lag_half_step=.5 / fps,
            boundary_times=args.boundary_times)
        pd.DataFrame({
            "window_center_sec": np.tile(times, len(lags)),
            "guitar_window_start_sec": np.tile(frames[starts] / fps, len(lags)),
            "lag_sec": np.repeat(lag_seconds, len(times)),
            "correlation": corr.ravel(), "n_samples": counts.ravel(),
        }).to_csv(output / f"{stem}_time_lag_correlation.csv", index=False)
        print(f"{stem}: {corr.shape}, {np.isfinite(corr).sum()} valid cells")
    metadata = {
        "source": str(source), "speed_column": "speed_norm_s", "cameras": cameras,
        "source_verification": "All original segment peaks match summary.csv",
        "bpm": args.bpm, "fps": fps, "window_beats": args.window_beats,
        "hop_beats": args.hop_beats, "window_frames": window, "hop_frames": hop,
        "actual_window_sec": window / fps, "actual_hop_sec": hop / fps,
        "maximum_lag_sec": maximum_lag / fps, "minimum_valid_pairs": 20,
        "definition": "Pearson(G[t:t+window], B[t+lag:t+lag+window]); "
                      "each pair uses finite samples only; both windows within segment",
        "time_axis": "guitar window center", "color_limits": [-1, 1],
        "boundary_times_sec": args.boundary_times,
        "significance_test": "none",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
