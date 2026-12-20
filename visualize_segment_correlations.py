from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from musician_interaction.features import (
    performer_cross_correlations, upper_body_motion_from_keypoints,
)
from musician_interaction.video import FPS


@dataclass(frozen=True)
class Interval:
    slug: str
    label: str
    start_sec: float
    end_sec: float


INTERVALS = (
    Interval("00_35", "0–35 s", 0.0, 35.0),
    Interval("35_49", "35–49 s", 35.0, 49.0),
    Interval("49_91", "49–91 s", 49.0, 91.0),
    Interval("91_111", "91–111 s", 91.0, 111.0),
    Interval("111_127", "111–127 s", 111.0, 127.0),
)

PERFORMERS = ("guitarist", "bassist")
CAMERAS = {"guitarist": "cam_guitar_close", "bassist": "cam_bass_close"}
PLOT_COLORS = {"guitarist": "#d62728", "bassist": "#1f77b4"}
BGR_COLORS = {"guitarist": (50, 70, 230), "bassist": (230, 130, 40)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Visualize segment-wise performer cross-correlation evidence"
    )
    parser.add_argument("--motion", default="out/mvp/tables/motion_features.csv")
    parser.add_argument("--keypoints", default="out/mvp/tables/pose_keypoints_2d.csv")
    parser.add_argument("--guitar-video", default="movie/exp_2026_08_29/GX010235.mov")
    parser.add_argument("--bass-video", default="movie/exp_2026_08_29/GX010262.mov")
    parser.add_argument("--output-dir", default="out/mvp/correlation_segments_close_robust")
    parser.add_argument(
        "--segments",
        help="comma-separated time ranges, for example: 37-49,49-91,91-111,111-127",
    )
    parser.add_argument("--max-lag-seconds", type=float, default=2.0)
    parser.add_argument("--top-events", type=int, default=3)
    parser.add_argument("--clip-seconds", type=float, default=3.0)
    return parser


def parse_intervals(value: str | None) -> tuple[Interval, ...]:
    if value is None:
        return INTERVALS
    intervals = []
    for item in value.split(","):
        start_text, separator, end_text = item.strip().partition("-")
        if not separator:
            raise ValueError(f"Invalid segment {item!r}; expected START-END")
        start_sec, end_sec = float(start_text), float(end_text)
        if start_sec < 0 or end_sec <= start_sec:
            raise ValueError(f"Invalid segment {item!r}; require 0 <= START < END")
        slug = f"{start_sec:g}_{end_sec:g}".replace(".", "p")
        intervals.append(Interval(slug, f"{start_sec:g}–{end_sec:g} s", start_sec, end_sec))
    if not intervals:
        raise ValueError("At least one segment is required")
    return tuple(intervals)


def interval_motion(motion: pd.DataFrame, interval: Interval) -> pd.DataFrame:
    return motion[
        motion["time_sec"].ge(interval.start_sec)
        & motion["time_sec"].lt(interval.end_sec)
    ].copy()


def peak_correlation(segment: pd.DataFrame, fps: float,
                     max_lag_seconds: float) -> pd.Series:
    cross = performer_cross_correlations(segment, fps, max_lag_seconds, {
        "label": "close_pair", "cameras": CAMERAS,
    })
    selected = cross[cross["camera"].eq("close_pair")].dropna(subset=["correlation"])
    if selected.empty:
        raise ValueError("No valid close-camera cross-correlation values")
    return selected.loc[selected["correlation"].abs().idxmax()]


def aligned_pairs(segment: pd.DataFrame, lag_frames: int) -> pd.DataFrame:
    upper = segment[
        segment["feature"].eq("upper_body")
    ]
    guitar = upper[
        upper["camera"].eq(CAMERAS["guitarist"])
        & upper["performer"].eq("guitarist")
    ][
        ["frame_idx", "time_sec", "x", "y", "speed_norm_s"]
    ].drop_duplicates("frame_idx")
    bass = upper[
        upper["camera"].eq(CAMERAS["bassist"])
        & upper["performer"].eq("bassist")
    ][
        ["frame_idx", "time_sec", "x", "y", "speed_norm_s"]
    ].drop_duplicates("frame_idx")
    guitar = guitar.rename(columns={
        "frame_idx": "guitar_frame", "time_sec": "guitar_time_sec",
        "x": "guitar_x", "y": "guitar_y", "speed_norm_s": "guitar_speed",
    })
    bass = bass.rename(columns={
        "frame_idx": "bass_frame", "time_sec": "bass_time_sec",
        "x": "bass_x", "y": "bass_y", "speed_norm_s": "bass_speed",
    })
    guitar["bass_frame"] = guitar["guitar_frame"] + lag_frames
    pairs = guitar.merge(bass, on="bass_frame", how="inner")
    pairs = pairs.dropna(subset=["guitar_speed", "bass_speed"]).copy()
    for prefix in ("guitar", "bass"):
        values = pairs[f"{prefix}_speed"]
        std = float(values.std(ddof=0))
        pairs[f"{prefix}_z"] = (values - values.mean()) / std if std > 0 else np.nan
    pairs["correlation_contribution"] = pairs["guitar_z"] * pairs["bass_z"]
    return pairs


def select_contributing_events(pairs: pd.DataFrame, correlation: float, count: int,
                               minimum_separation_frames: int) -> pd.DataFrame:
    candidates = pairs.sort_values(
        "correlation_contribution", ascending=correlation < 0
    )
    selected = []
    for index, row in candidates.iterrows():
        frame = int(row["guitar_frame"])
        if all(abs(frame - int(item["guitar_frame"])) >= minimum_separation_frames
               for item in selected):
            selected.append(row)
        if len(selected) >= count:
            break
    return pd.DataFrame(selected).reset_index(drop=True)


def read_video_frame(path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx):
            raise RuntimeError(f"Cannot seek {path} to frame {frame_idx}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read {path} frame {frame_idx}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def performer_series(segment: pd.DataFrame, performer: str) -> pd.DataFrame:
    return segment[
        segment["camera"].eq(CAMERAS[performer])
        & segment["performer"].eq(performer)
        & segment["feature"].eq("upper_body")
    ].sort_values("frame_idx").drop_duplicates("frame_idx")


def save_diagnostic_figure(interval: Interval, segment: pd.DataFrame, pairs: pd.DataFrame,
                           events: pd.DataFrame, peak: pd.Series,
                           guitar_video_path: Path, bass_video_path: Path,
                           output_path: Path) -> None:
    midpoint = int(round((segment["frame_idx"].min() + segment["frame_idx"].max()) / 2))
    guitar_background = read_video_frame(guitar_video_path, midpoint)
    bass_background = read_video_frame(bass_video_path, midpoint)
    background = np.hstack([guitar_background, bass_background])
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    position_ax = axes[0, 0]
    position_ax.imshow(background, alpha=.58)
    for panel_index, performer in enumerate(PERFORMERS):
        data = performer_series(segment, performer).dropna(subset=["x", "y"])
        x_offset = panel_index * guitar_background.shape[1]
        position_ax.scatter(
            data["x"] + x_offset, data["y"], s=5, alpha=.12,
            color=PLOT_COLORS[performer],
            label=f"{performer} positions",
        )
        position_ax.scatter(
            [data["x"].mean() + x_offset], [data["y"].mean()], s=260, marker="*",
            edgecolor="white", linewidth=1.2, color=PLOT_COLORS[performer],
            label=f"{performer} mean",
        )
    position_ax.axvline(guitar_background.shape[1], color="white", lw=1.5)
    position_ax.text(
        guitar_background.shape[1] * .5, 45, "cam_guitar_close", color="white",
        ha="center", va="top", fontsize=10,
    )
    position_ax.text(
        guitar_background.shape[1] * 1.5, 45, "cam_bass_close", color="white",
        ha="center", va="top", fontsize=10,
    )
    position_ax.set_title("Close-camera upper-body positions and mean positions")
    position_ax.set_xlim(0, background.shape[1])
    position_ax.set_ylim(background.shape[0], 0)
    position_ax.legend(fontsize=8, loc="upper right")

    speed_ax = axes[0, 1]
    for performer in PERFORMERS:
        data = performer_series(segment, performer)
        speed_ax.plot(
            data["time_sec"], data["speed_norm_s"], lw=1,
            color=PLOT_COLORS[performer], label=performer,
        )
    for number, row in events.iterrows():
        speed_ax.axvline(row["guitar_time_sec"], color="#d62728", alpha=.45, ls="--")
        speed_ax.axvline(row["bass_time_sec"], color="#1f77b4", alpha=.45, ls=":")
        speed_ax.text(
            row["guitar_time_sec"], speed_ax.get_ylim()[1], str(number + 1),
            ha="center", va="top", fontsize=8,
        )
    speed_ax.set(
        title="Raw upper-body speed (numbered lines are strongest contributors)",
        xlabel="video time (s)", ylabel="normalized speed / s",
    )
    speed_ax.legend()
    speed_ax.grid(alpha=.2)

    aligned_ax = axes[1, 0]
    aligned_ax.plot(
        pairs["guitar_time_sec"], pairs["guitar_z"], lw=.9,
        color=PLOT_COLORS["guitarist"], label="guitarist z-speed at t",
    )
    aligned_ax.plot(
        pairs["guitar_time_sec"], pairs["bass_z"], lw=.9,
        color=PLOT_COLORS["bassist"], label="bassist z-speed at t + lag",
    )
    for number, row in events.iterrows():
        aligned_ax.axvline(row["guitar_time_sec"], color="black", alpha=.35, ls="--")
        aligned_ax.text(
            row["guitar_time_sec"], aligned_ax.get_ylim()[1], str(number + 1),
            ha="center", va="top", fontsize=8,
        )
    aligned_ax.axhline(0, color="black", lw=.6)
    aligned_ax.set(
        title=f"Lag-aligned standardized speeds (lag={peak['lag_sec']:+.3f} s)",
        xlabel="guitarist reference time (s)", ylabel="z-score",
    )
    aligned_ax.legend(fontsize=8)
    aligned_ax.grid(alpha=.2)

    scatter_ax = axes[1, 1]
    scatter_ax.scatter(
        pairs["guitar_speed"], pairs["bass_speed"], s=12, alpha=.3, color="#555555"
    )
    for number, row in events.iterrows():
        scatter_ax.scatter(
            row["guitar_speed"], row["bass_speed"], s=90,
            color="#ffbf00", edgecolor="black", zorder=3,
        )
        scatter_ax.annotate(
            str(number + 1), (row["guitar_speed"], row["bass_speed"]),
            xytext=(5, 5), textcoords="offset points",
        )
    if pairs["guitar_speed"].nunique() > 1:
        slope, intercept = np.polyfit(pairs["guitar_speed"], pairs["bass_speed"], 1)
        x_line = np.linspace(pairs["guitar_speed"].min(), pairs["guitar_speed"].max(), 100)
        scatter_ax.plot(x_line, slope * x_line + intercept, color="black", lw=1)
    scatter_ax.set(
        title=f"Paired speeds: r={peak['correlation']:+.3f}, n={len(pairs)}",
        xlabel="guitarist speed at t",
        ylabel=f"bassist speed at t {peak['lag_sec']:+.3f} s",
    )
    scatter_ax.grid(alpha=.2)

    fig.suptitle(
        f"{interval.label}: strongest |correlation| at lag {peak['lag_sec']:+.3f} s "
        f"(r={peak['correlation']:+.3f})",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, .96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def motion_lookup(segment: pd.DataFrame) -> dict[str, dict[int, tuple[float, float, float]]]:
    result: dict[str, dict[int, tuple[float, float, float]]] = {}
    for performer in PERFORMERS:
        data = performer_series(segment, performer)
        result[performer] = {
            int(row.frame_idx): (float(row.x), float(row.y), float(row.speed_norm_s))
            for row in data.itertuples()
        }
    return result


def draw_cross(canvas: np.ndarray, point: tuple[int, int], color: tuple[int, int, int],
               size: int = 11) -> None:
    x, y = point
    cv2.line(canvas, (x - size, y), (x + size, y), color, 2, cv2.LINE_AA)
    cv2.line(canvas, (x, y - size), (x, y + size), color, 2, cv2.LINE_AA)


def annotate_panel(frame: np.ndarray, frame_idx: int, lookup, means, highlight: str,
                   fps: float, panel_label: str) -> np.ndarray:
    panel = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    scale_x = panel.shape[1] / frame.shape[1]
    scale_y = panel.shape[0] / frame.shape[0]
    overlay = panel.copy()
    cv2.rectangle(overlay, (0, 0), (640, 58), (0, 0, 0), -1)
    cv2.addWeighted(overlay, .62, panel, .38, 0, panel)
    cv2.putText(
        panel, panel_label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, .55,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        panel, f"video time={frame_idx / fps:.3f} s  frame={frame_idx}", (12, 47),
        cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1, cv2.LINE_AA,
    )
    color = BGR_COLORS[highlight]
    mean_x, mean_y = means[highlight]
    draw_cross(panel, (int(mean_x * scale_x), int(mean_y * scale_y)), color)
    value = lookup[highlight].get(frame_idx)
    if value is not None and np.isfinite(value).all():
        x, y, speed = value
        cv2.circle(
            panel, (int(x * scale_x), int(y * scale_y)), 10, color,
            3, cv2.LINE_AA,
        )
        cv2.putText(
            panel, f"{highlight}: v={speed:.4f}",
            (12, 334), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA,
        )
    return panel


def chart_background(segment: pd.DataFrame, width: int = 1280,
                     height: int = 240) -> tuple[np.ndarray, Callable[[float], int]]:
    canvas = np.full((height, width, 3), 250, dtype=np.uint8)
    left, right, top, bottom = 72, width - 25, 52, height - 35
    series = {performer: performer_series(segment, performer) for performer in PERFORMERS}
    start = float(segment["time_sec"].min())
    end = float(segment["time_sec"].max())
    maximum = max(float(data["speed_norm_s"].max()) for data in series.values())
    maximum = maximum if np.isfinite(maximum) and maximum > 0 else 1.0

    def x_coord(time_sec: float) -> int:
        return int(round(left + (time_sec - start) / max(end - start, 1e-9) * (right - left)))

    def y_coord(speed: float) -> int:
        return int(round(bottom - speed / maximum * (bottom - top)))

    cv2.line(canvas, (left, bottom), (right, bottom), (40, 40, 40), 1)
    cv2.line(canvas, (left, top), (left, bottom), (40, 40, 40), 1)
    cv2.putText(canvas, "upper-body speed", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{start:.1f} s", (left - 15, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{end:.1f} s", (right - 45, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"max={maximum:.3f}", (8, 41), cv2.FONT_HERSHEY_SIMPLEX,
                .42, (30, 30, 30), 1, cv2.LINE_AA)
    for performer, data in series.items():
        valid = data.dropna(subset=["time_sec", "speed_norm_s"])
        points = np.array([
            [x_coord(float(row.time_sec)), y_coord(float(row.speed_norm_s))]
            for row in valid.itertuples()
        ], dtype=np.int32)
        if len(points) > 1:
            cv2.polylines(canvas, [points], False, BGR_COLORS[performer], 1, cv2.LINE_AA)
        legend_x = 315 if performer == "bassist" else 175
        cv2.putText(canvas, performer, (legend_x, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, BGR_COLORS[performer], 1, cv2.LINE_AA)
    return canvas, x_coord


def save_comparison_video(interval: Interval, segment: pd.DataFrame, events: pd.DataFrame,
                          lag_frames: int, correlation: float,
                          guitar_video_path: Path, bass_video_path: Path,
                          output_path: Path, fps: float, clip_seconds: float) -> None:
    cap_guitar = cv2.VideoCapture(str(guitar_video_path))
    cap_bass = cv2.VideoCapture(str(bass_video_path))
    if not cap_guitar.isOpened() or not cap_bass.isOpened():
        raise FileNotFoundError(
            f"Cannot open close videos: {guitar_video_path}, {bass_video_path}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 600)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create {output_path}")
    lookup = motion_lookup(segment)
    means = {
        performer: (
            performer_series(segment, performer)["x"].mean(),
            performer_series(segment, performer)["y"].mean(),
        )
        for performer in PERFORMERS
    }
    chart, x_coord = chart_background(segment)
    segment_start = int(segment["frame_idx"].min())
    segment_end = int(segment["frame_idx"].max())
    clip_frames = max(1, int(round(clip_seconds * fps)))
    try:
        for event_number, event in events.iterrows():
            allowed_start = max(segment_start, segment_start - lag_frames)
            allowed_end = min(segment_end, segment_end - lag_frames)
            start = int(event["guitar_frame"]) - clip_frames // 2
            start = max(allowed_start, min(start, allowed_end - clip_frames + 1))
            cap_guitar.set(cv2.CAP_PROP_POS_FRAMES, start)
            cap_bass.set(cv2.CAP_PROP_POS_FRAMES, start + lag_frames)
            for offset in range(clip_frames):
                guitar_frame_idx = start + offset
                bass_frame_idx = guitar_frame_idx + lag_frames
                ok_guitar, guitar_frame = cap_guitar.read()
                ok_bass, bass_frame = cap_bass.read()
                if not ok_guitar or not ok_bass:
                    break
                left = annotate_panel(
                    guitar_frame, guitar_frame_idx, lookup, means, "guitarist", fps,
                    f"Event {event_number + 1}: cam_guitar_close, guitarist at t",
                )
                right = annotate_panel(
                    bass_frame, bass_frame_idx, lookup, means, "bassist", fps,
                    f"cam_bass_close, bassist at t {lag_frames / fps:+.3f} s",
                )
                current_chart = chart.copy()
                cv2.line(
                    current_chart, (x_coord(guitar_frame_idx / fps), 50),
                    (x_coord(guitar_frame_idx / fps), 205), (50, 70, 230), 2,
                )
                cv2.line(
                    current_chart, (x_coord(bass_frame_idx / fps), 50),
                    (x_coord(bass_frame_idx / fps), 205), (230, 130, 40), 2,
                )
                interval_label = interval.label.replace("–", "-")
                cv2.putText(
                    current_chart,
                    f"{interval_label}  peak lag={lag_frames / fps:+.3f} s  "
                    f"r={correlation:+.3f}  (crosses=interval mean positions)",
                    (430, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20),
                    1, cv2.LINE_AA,
                )
                writer.write(np.vstack([np.hstack([left, right]), current_chart]))
    finally:
        writer.release()
        cap_guitar.release()
        cap_bass.release()


def save_full_close_correlation(motion: pd.DataFrame, fps: float, max_lag_seconds: float,
                                output_dir: Path) -> pd.DataFrame:
    result = performer_cross_correlations(motion, fps, max_lag_seconds, {
        "label": "close_pair", "cameras": CAMERAS,
    })
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "performer_cross_correlation_close.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result["lag_sec"], result["correlation"], color="#5b3f95")
    ax.axvline(0, color="black", lw=.8)
    ax.set(
        title="Robust cross-camera correlation: guitar close vs bass close",
        xlabel="lag (s); positive = bassist follows guitarist",
        ylabel="correlation",
    )
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "performer_cross_correlation_close.png", dpi=150)
    plt.close(fig)
    return result


def main() -> None:
    args = build_parser().parse_args()
    intervals = parse_intervals(args.segments)
    motion_path = Path(args.motion)
    keypoints_path = Path(args.keypoints)
    guitar_video_path = Path(args.guitar_video)
    bass_video_path = Path(args.bass_video)
    output_dir = Path(args.output_dir)
    original_motion = pd.read_csv(motion_path)
    keypoints = pd.read_csv(keypoints_path)
    fps = float(FPS)
    frame_sizes = {
        str(camera): (int(data["frame_width"].iloc[0]), int(data["frame_height"].iloc[0]))
        for camera, data in original_motion.groupby("camera")
    }
    robust_upper_body = upper_body_motion_from_keypoints(
        keypoints, fps, frame_sizes, config={
            "minimum_body_scale_px": 20.0,
            "smoothing": {
                "method": "gaussian", "radius_frames": 3,
                "gaussian_sigma_frames": 1.5,
            },
        },
    )
    motion = pd.concat([
        original_motion[~original_motion["feature"].eq("upper_body")], robust_upper_body,
    ], ignore_index=True, sort=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    robust_upper_body.to_csv(output_dir / "upper_body_motion_robust.csv", index=False)
    full_cross = save_full_close_correlation(
        motion, fps, args.max_lag_seconds, output_dir
    )
    full_peak = full_cross.loc[full_cross["correlation"].abs().idxmax()]
    print(
        "created full close-camera correlation: "
        f"r={full_peak['correlation']:+.6f}, lag={full_peak['lag_sec']:+.6f} s"
    )
    summaries = []
    for interval in intervals:
        segment = interval_motion(motion, interval)
        peak = peak_correlation(segment, fps, args.max_lag_seconds)
        lag_frames = int(peak["lag_frames"])
        pairs = aligned_pairs(segment, lag_frames)
        events = select_contributing_events(
            pairs, float(peak["correlation"]), args.top_events,
            max(1, int(round(args.clip_seconds * fps))),
        )
        figure_path = output_dir / f"{interval.slug}_diagnostic.png"
        video_output_path = output_dir / f"{interval.slug}_top_contributors.mp4"
        save_diagnostic_figure(
            interval, segment, pairs, events, peak,
            guitar_video_path, bass_video_path, figure_path,
        )
        save_comparison_video(
            interval, segment, events, lag_frames, float(peak["correlation"]),
            guitar_video_path, bass_video_path, video_output_path, fps, args.clip_seconds,
        )
        upper = segment[
            segment["feature"].eq("upper_body")
        ]
        row = {
            "interval": interval.label,
            "start_sec": interval.start_sec,
            "end_sec": interval.end_sec,
            "lag_frames": lag_frames,
            "lag_sec": float(peak["lag_sec"]),
            "correlation": float(peak["correlation"]),
            "n_samples": len(pairs),
            "motion_method": "fixed_4_point_body_scale_smoothed_2d",
            "diagnostic_figure": str(figure_path),
            "comparison_video": str(video_output_path),
        }
        for performer in PERFORMERS:
            selected = upper[
                upper["camera"].eq(CAMERAS[performer])
                & upper["performer"].eq(performer)
            ]
            row[f"{performer}_camera"] = CAMERAS[performer]
            row[f"{performer}_mean_x"] = float(selected["x"].mean())
            row[f"{performer}_mean_y"] = float(selected["y"].mean())
        for number, event in events.iterrows():
            row[f"event_{number + 1}_guitar_time_sec"] = float(event["guitar_time_sec"])
            row[f"event_{number + 1}_bass_time_sec"] = float(event["bass_time_sec"])
            row[f"event_{number + 1}_contribution"] = float(
                event["correlation_contribution"]
            )
        summaries.append(row)
        print(f"created {figure_path} and {video_output_path}")
    summary = pd.DataFrame(summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(summary[["interval", "lag_sec", "correlation", "n_samples"]].to_string(index=False))


if __name__ == "__main__":
    main()
