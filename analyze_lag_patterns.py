"""Extract and compare time-lag correlation patterns from saved song outputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from musician_interaction.lag_pattern_corpus import (
    BEAT_TARGETS, BEAT_TOLERANCE, MOTION_TREND_THRESHOLD, analyze_song,
)
from musician_interaction.lag_patterns import PatternSettings


PAIR_KEYS = ["song_id", "performer_a", "performer_b"]
INTERVAL_COLUMNS = PAIR_KEYS + """
    pattern start_sec end_sec duration_sec n_windows first_center_sec last_center_sec
    source_a_start_sec source_a_end_sec timeline_third scene_a scene_b identity_epoch_a identity_epoch_b
    motion_context motion_context_fraction mean_speed_a mean_speed_b mean_speed_trend_a mean_speed_trend_b
    vertical_displacement_share_a vertical_displacement_share_b
    mean_r min_r max_r min_n_samples period_sec period_iqr_sec mean_periodic_amplitude mean_periodic_r2
    bpm bpm_source period_beats beat_class phase_mean_deg phase_peak_lag_mod_period_sec
    phase_resultant_length phase_stable_fraction phase_stable_span_sec source_heatmap source_video tracking_video
    tracking_video_zero_sec
""".split()
CONTEXT_COLUMNS = PAIR_KEYS + """
    scene_a scene_b timeline_third motion_context eligible_windows eligible_sec
    red_sec red_fraction periodic_sec periodic_fraction
""".split()
BEAT_COLUMNS = PAIR_KEYS + """
    beat_class intervals periodic_sec fraction_periodic_time median_period_sec median_period_beats
    median_interval_duration_sec median_phase_resultant_length median_phase_stable_span_sec
""".split()


def summarize_beats(intervals: pd.DataFrame) -> pd.DataFrame:
    periodic = intervals.loc[intervals.pattern.eq("periodic")].copy()
    if periodic.empty:
        return pd.DataFrame(columns=BEAT_COLUMNS)
    beat = (
        periodic.groupby([*PAIR_KEYS, "beat_class"], as_index=False)
        .agg(intervals=("period_sec", "size"), periodic_sec=("duration_sec", "sum"),
             median_period_sec=("period_sec", "median"), median_period_beats=("period_beats", "median"),
             median_interval_duration_sec=("duration_sec", "median"),
             median_phase_resultant_length=("phase_resultant_length", "median"),
             median_phase_stable_span_sec=("phase_stable_span_sec", "median"))
    )
    totals = beat.groupby(PAIR_KEYS).periodic_sec.transform("sum")
    beat["fraction_periodic_time"] = beat.periodic_sec / totals
    return beat.reindex(columns=BEAT_COLUMNS)


def save_comparison(path: Path, context: pd.DataFrame, intervals: pd.DataFrame, songs: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, (red, beats, phase) = plt.subplots(1, 3, figsize=(14.2, 4.7), layout="constrained")
    fig.suptitle(f"Lag correlation patterns across {len(songs)} songs", fontsize=15)
    grouped = context.groupby("motion_context")[["red_sec", "eligible_sec"]].sum()
    red_rate = (100 * grouped.red_sec / grouped.eligible_sec).sort_values()
    if not red_rate.empty:
        red.barh(red_rate.index.str.replace("_", " "), red_rate, color="#a53236")
    red.set(title="Broad positive correlation", xlabel="Red time / eligible time (%)")

    periodic = intervals.loc[intervals.pattern.eq("periodic")]
    labels = [f"{target:g}" for target in BEAT_TARGETS] + ["other", "unavailable"]
    beat_time = periodic.groupby("beat_class").duration_sec.sum().reindex(labels, fill_value=0)
    if beat_time.sum():
        beats.bar(beat_time.index, 100 * beat_time / beat_time.sum(), color="#27658a")
    beats.tick_params(axis="x", labelrotation=35)
    beats.set(title="Period in musical beats", xlabel="Beats per cycle", ylabel="Share of periodic time (%)")

    repeated = periodic.loc[periodic.phase_stable_span_sec.notna()]
    if not repeated.empty:
        phase.scatter(repeated.duration_sec, repeated.phase_stable_span_sec,
                      alpha=0.25, s=8, linewidth=0, color="#27658a")
        bound = repeated.duration_sec.max()
        phase.plot([0, bound], [0, bound], linestyle="--", linewidth=1, color="#666666")
    phase.set(title="Relative phase persistence", xlabel="Periodic interval (s)",
              ylabel="Longest stable phase span (s)", xlim=(0, None), ylim=(0, None))
    for ax in (red, beats, phase):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is red else "y", color="#dddddd", linewidth=0.7)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_results(output: Path, input_dir: Path, settings: PatternSettings, results: list[dict]) -> dict:
    intervals = pd.DataFrame([row for result in results for row in result["episodes"]], columns=INTERVAL_COLUMNS)
    intervals = intervals.sort_values([*PAIR_KEYS, "start_sec", "pattern"], ignore_index=True)
    intervals.insert(0, "interval_id", [f"{i + 1:07d}" for i in range(len(intervals))])
    songs = pd.DataFrame([result["song"] for result in results])
    pairs = pd.DataFrame([row for result in results for row in result["pairs"]])
    contexts = pd.DataFrame([row for result in results for row in result["contexts"]], columns=CONTEXT_COLUMNS)
    beats = summarize_beats(intervals)
    metadata = {
        "input_dir": str(input_dir), "settings": asdict(settings),
        "beat_targets": BEAT_TARGETS.tolist(), "beat_class_relative_tolerance": BEAT_TOLERANCE,
        "motion_trend_threshold": MOTION_TREND_THRESHOLD,
        "song_count": len(songs), "pair_count": len(pairs),
        "eligible_song_count": int(songs.eligible_pairs.gt(0).sum()),
        "eligible_pair_count": sum(pair["eligible_windows"] > 0 for result in results for pair in result["pairs"]),
        "interval_counts": {name: int(intervals.pattern.eq(name).sum()) for name in ("red", "periodic")},
        "time_basis": "Original-video time and half-open bins centered on heatmap columns",
        "lag_sign": "A positive peak lag matches the second performer's later window",
        "phase_basis": "Phase of the fitted correlation peak, wrapped to one period",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        stage = Path(staging)
        tables = {
            "intervals.csv": intervals, "song_summary.csv": songs, "pair_summary.csv": pairs,
            "motion_context.csv": contexts, "periodic_beats.csv": beats,
        }
        for filename, data in tables.items():
            data.to_csv(stage / filename, index=False, float_format="%.8g", encoding="utf-8-sig")
        save_comparison(stage / "comparison.png", contexts, intervals, songs)
        (stage / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
        output.mkdir(exist_ok=True)
        for filename in (*tables, "comparison.png", "metadata.json"):
            (stage / filename).replace(output / filename)
    return metadata


def parse_args() -> argparse.Namespace:
    defaults = PatternSettings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("out/movie_direct_gpu"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/movie_direct_gpu_lag_patterns"))
    parser.add_argument("--jobs", type=int, default=4, help="Number of songs processed concurrently")
    parser.add_argument("--song", action="append", help="Analyze a folder name or unique prefix (repeatable)")
    parser.add_argument("--tempo-overrides", type=Path, help="Optional CSV with song_id and bpm columns")
    parser.add_argument("--red-min-r", type=float, default=defaults.red_min_r,
                        help="Require every lag to be strictly above this r")
    parser.add_argument("--min-sample-fraction", type=float, default=defaults.min_sample_fraction)
    parser.add_argument("--min-period-sec", type=float, default=defaults.min_period_sec)
    parser.add_argument("--max-period-sec", type=float, default=defaults.max_period_sec)
    parser.add_argument("--min-periodic-r2", type=float, default=defaults.min_periodic_r2)
    parser.add_argument("--min-periodic-amplitude", type=float, default=defaults.min_periodic_amplitude)
    parser.add_argument("--min-duration-sec", type=float, default=defaults.min_duration_sec,
                        help="Minimum duration of a run of detected columns")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one")
    if not 0 <= args.red_min_r < 1 or not 0 < args.min_sample_fraction <= 1:
        parser.error("red-min-r must be in [0, 1) and min-sample-fraction in (0, 1]")
    if not 0 < args.min_period_sec < args.max_period_sec < np.inf:
        parser.error("period bounds must be finite, positive, and increasing")
    if not 0 <= args.min_periodic_r2 <= 1 or not 0 < args.min_periodic_amplitude <= 1:
        parser.error("min-periodic-r2 must be in [0, 1] and min-periodic-amplitude in (0, 1]")
    if not 0 <= args.min_duration_sec < np.inf:
        parser.error("min-duration-sec must be finite and nonnegative")
    return args


def main() -> None:
    args = parse_args()
    root, output = args.input_dir.resolve(), args.output_dir.resolve()
    if output == root or root in output.parents:
        raise SystemExit("Select an output directory outside the input directory.")
    songs = sorted(path.parent.parent for path in root.glob("*/time_lag_correlation/metadata.json"))
    if (root / "time_lag_correlation" / "metadata.json").is_file():
        songs.append(root)
    if not songs:
        raise SystemExit(f"No time-lag correlation metadata found in {root}")
    if args.song:
        selected = set()
        for prefix in args.song:
            matches = [song for song in songs if song.name.startswith(prefix)]
            exact = [song for song in matches if song.name == prefix]
            matches = exact or matches
            if len(matches) != 1:
                raise SystemExit(f"Expected one song for {prefix!r}, found {len(matches)}")
            selected.add(matches[0])
        songs = sorted(selected)
    overrides = {}
    if args.tempo_overrides is not None:
        table = pd.read_csv(args.tempo_overrides, dtype={"song_id": str})
        if table.song_id.isna().any() or table.song_id.duplicated().any():
            raise SystemExit("Each tempo override must have a unique song_id.")
        bpm = pd.to_numeric(table.bpm, errors="coerce")
        if not (np.isfinite(bpm) & bpm.gt(0)).all():
            raise SystemExit("Tempo overrides must have positive, finite BPM values.")
        overrides = dict(zip(table.song_id, bpm))
    settings = replace(PatternSettings(), **{name: getattr(args, name) for name in (
        "red_min_r", "min_sample_fraction", "min_period_sec", "max_period_sec",
        "min_periodic_r2", "min_periodic_amplitude", "min_duration_sec",
    )})
    results = {}
    if args.jobs == 1:
        for song in songs:
            results[song] = analyze_song(song, settings, overrides.get(song.name))
            print(f"[{len(results)}/{len(songs)}] {song.name}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(songs))) as pool:
            futures = {pool.submit(analyze_song, song, settings, overrides.get(song.name)): song for song in songs}
            for future in as_completed(futures):
                song = futures[future]
                try:
                    results[song] = future.result()
                except Exception as error:
                    raise RuntimeError(f"Could not analyze {song.name}") from error
                print(f"[{len(results)}/{len(songs)}] {song.name}", flush=True)
    metadata = write_results(output, root, settings, [results[song] for song in songs])
    counts = metadata["interval_counts"]
    print(f"Saved {counts['red']} red and {counts['periodic']} periodic intervals to {output}", flush=True)


if __name__ == "__main__":
    main()
