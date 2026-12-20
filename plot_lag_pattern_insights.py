"""Plot periodic lag correlations from an existing analyze_lag_patterns export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from musician_interaction.lag_patterns import PatternSettings, periodic_columns, read_lag_grid


BLUE = "#27658a"
RED = "#a53236"
DURATION_EDGES = [0, 1, 2, 5, 10, np.inf]
DURATION_LABELS = ["<1", "1–<2", "2–<5", "5–<10", "≥10"]


def periodic_rates(context: pd.DataFrame, group: str) -> pd.Series:
    totals = context.groupby(group)[["periodic_sec", "eligible_sec"]].sum()
    return 100 * totals.periodic_sec / totals.eligible_sec.where(totals.eligible_sec.gt(0))


def phase_by_duration(periodic: pd.DataFrame) -> pd.DataFrame:
    repeated = periodic.loc[periodic.phase_stable_span_sec.notna()]
    groups = pd.cut(repeated.duration_sec, DURATION_EDGES, labels=DURATION_LABELS, right=False)
    # The CSV rounds elapsed times, so allow a small numerical tolerance.
    full = np.isclose(repeated.phase_stable_span_sec, repeated.duration_sec)
    counts = pd.Series(full, index=repeated.index).groupby(groups, observed=False).agg(["sum", "size"])
    counts["percent"] = 100 * counts["sum"] / counts["size"].where(counts["size"].gt(0))
    return counts


def plot_overview(path: Path, context: pd.DataFrame, periodic: pd.DataFrame, metadata: dict) -> None:
    fig, ((motion, timeline), (beat, phase)) = plt.subplots(
        2, 2, figsize=(12.8, 8.3), layout="constrained",
    )
    fig.suptitle(
        f"Alternating red–blue lag correlations · {metadata['eligible_song_count']} analyzable songs "
        f"· {len(periodic):,} intervals", fontsize=16,
    )
    motion_rate = periodic_rates(context, "motion_context").dropna().sort_values()
    course_rate = periodic_rates(context, "timeline_third").reindex(["opening", "middle", "ending"])
    exposure = context.eligible_sec.sum()
    baseline = 100 * context.periodic_sec.sum() / exposure if exposure else np.nan
    max_rate = motion_rate.max() if not motion_rate.empty else 1

    if not motion_rate.empty:
        bars = motion.barh(motion_rate.index.str.replace("_", " "), motion_rate, color=BLUE)
        motion.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=9)
    motion.set(title="A  |  Movement context", xlabel="Periodic time / eligible time (%)",
               xlim=(0, max(1, max_rate * 1.22)))
    timeline_data = course_rate.dropna()
    if not timeline_data.empty:
        bars = timeline.bar(timeline_data.index, timeline_data, width=0.55, color=BLUE)
        timeline.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=10)
        timeline.set_ylim(0, max(1, timeline_data.max() * 1.23, baseline * 1.23))
    if np.isfinite(baseline):
        motion.axvline(baseline, color="#616873", linewidth=1, linestyle="--")
        timeline.axhline(baseline, color="#616873", linewidth=1, linestyle="--",
                         label=f"All eligible time: {baseline:.2f}%")
        timeline.legend(loc="lower left", frameon=True)
    timeline.set(title="B  |  Position in the video (equal thirds)",
                 ylabel="Periodic time / eligible time (%)")

    with_tempo = periodic.loc[periodic.period_beats.gt(0)]
    if not with_tempo.empty:
        limit = max(1, np.ceil(with_tempo.period_beats.max()))
        edges = np.arange(0, limit + 0.05, 0.1)
        tolerance = metadata["beat_class_relative_tolerance"]
        for target in metadata["beat_targets"]:
            low, high = target * (1 - tolerance), target * (1 + tolerance)
            if low < limit and high > with_tempo.period_beats.min():
                beat.axvspan(low, min(high, limit), color=BLUE, alpha=0.11, linewidth=0)
                beat.axvline(target, linestyle=":", color=BLUE, linewidth=0.75, alpha=0.7)
        beat.hist(with_tempo.period_beats, bins=edges,
                  weights=100 * with_tempo.duration_sec / periodic.duration_sec.sum(),
                  color=BLUE, alpha=0.85, rwidth=0.91)
        beat.set_xlim(0, limit)
    beat.set(title="C  |  Continuous beat-period distribution",
             xlabel="Estimated beats per cycle (bin width = 0.1 beat)",
             ylabel="Share of periodic time (%)")

    counts = phase_by_duration(periodic)
    observed = counts.loc[counts["size"].gt(0)]
    bars = phase.bar(observed.index, observed.percent, color=BLUE, width=0.65)
    phase.bar_label(bars, labels=[f"{stable:,} / {total:,}"
                                  for stable, total in zip(observed["sum"], observed["size"])],
                    padding=4, fontsize=9)
    phase.set(title="D  |  Phase stable throughout the interval", xlabel="Periodic interval duration (s)",
              ylabel="Intervals stable throughout (%)", ylim=(0, 115))
    phase.set_yticks([0, 25, 50, 75, 100])
    tolerance = metadata["settings"]["phase_tolerance_deg"]
    phase.text(0.99, 0.96, f"Within ±{tolerance:g}° of mean phase\nSingle-column intervals excluded",
               transform=phase.transAxes,
               ha="right", va="top", fontsize=8, color="#4c5560")

    for ax in (motion, timeline, beat, phase):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x" if ax is motion else "y", color="#dddddd", linewidth=0.7)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_example(path: Path, periodic: pd.DataFrame, pairs: pd.DataFrame, settings: PatternSettings) -> None:
    # Show the longest observed stable phase span, with interval duration as tie breaker.
    episode = periodic.sort_values(["phase_stable_span_sec", "duration_sec", "interval_id"],
                                   ascending=[False, False, True]).iloc[0]
    keys = ["song_id", "performer_a", "performer_b"]
    pair = pairs.loc[pairs[keys].eq(episode[keys]).all(axis=1)].iloc[0]
    csv = Path(pair.source_csv)
    meta = json.loads((csv.parent / "metadata.json").read_text())
    shape = next(item["shape"] for item in meta["pairs"] if item["csv"] == csv.name)
    times, lags, values, _ = read_lag_grid(csv, shape)
    midpoint = (episode.first_center_sec + episode.last_center_sec) / 2
    center = np.argmin(abs(times - midpoint))
    visible = (times >= episode.start_sec - 2.5) & (times <= episode.end_sec + 2.5)
    hop, lag_step = meta["hop_frames"] / meta["fps"], lags[1] - lags[0]
    curve = values[center]
    cycle = periodic_columns(curve[None, :], lags, np.ones(1, dtype=bool), settings)

    fig, (heat, waveform) = plt.subplots(1, 2, figsize=(12.8, 4.8), layout="constrained",
                                         gridspec_kw={"width_ratios": [1.42, 1]})
    fig.suptitle(f"Example · song {episode.song_id.split('_', 1)[0]} · "
                 f"{episode.performer_a} / {episode.performer_b}", fontsize=15)
    time_edges = np.r_[times[visible] - hop / 2, times[visible][-1] + hop / 2]
    lag_edges = np.r_[lags - lag_step / 2, lags[-1] + lag_step / 2]
    pixels = heat.pcolormesh(time_edges, lag_edges, values[visible].T, shading="flat",
                             cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#dddddd"), vmin=-1, vmax=1)
    for boundary in (episode.start_sec, episode.end_sec):
        heat.axvline(boundary, color="black", linestyle=":", linewidth=1)
    heat.axvline(times[center], color="black", linestyle="--", linewidth=1, label="Column shown at right")
    heat.set(title=f"Detected interval · {episode.start_sec:.2f}–{episode.end_sec:.2f} s",
             xlabel="Original video time (s)", ylabel="Lag (s)")
    heat.legend(loc="upper left", frameon=True)
    fig.colorbar(pixels, ax=heat, label="Pearson r")

    waveform.fill_between(lags, 0, curve, where=curve >= 0, interpolate=True, color=RED, alpha=0.23)
    waveform.fill_between(lags, 0, curve, where=curve <= 0, interpolate=True, color=BLUE, alpha=0.24)
    waveform.plot(lags, curve, color="#242f3c", linewidth=1.3, label="Saved correlation")
    if np.isfinite(cycle.period[0]):
        fit = np.cos(2 * np.pi * lags / cycle.period[0] - cycle.phase[0])
        fit = curve.mean() + cycle.amplitude[0] * (fit - fit.mean())
        waveform.plot(lags, fit, color="#585f70", linewidth=1, linestyle="--",
                      label=f"Fitted period: {cycle.period[0]:.2f} s")
    waveform.axhline(0, linewidth=0.65, color="#616873")
    waveform.set(title=f"Lag profile at {times[center]:.2f} s", xlabel="Lag (s)", ylabel="Pearson r",
                 xlim=(lags[0], lags[-1]), ylim=(-1, 1))
    waveform.legend(loc="upper right", frameon=False)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("out/movie_direct_gpu_lag_patterns"))
    args = parser.parse_args()
    root = args.results_dir
    metadata = json.loads((root / "metadata.json").read_text())
    context = pd.read_csv(root / "motion_context.csv")
    intervals = pd.read_csv(root / "intervals.csv")
    periodic = intervals.loc[intervals.pattern.eq("periodic")]
    plot_overview(root / "periodic_comparison.png", context, periodic, metadata)
    print(root / "periodic_comparison.png")
    if not periodic.empty:
        pairs = pd.read_csv(root / "pair_summary.csv")
        plot_example(root / "periodic_example.png", periodic, pairs, PatternSettings(**metadata["settings"]))
        print(root / "periodic_example.png")


if __name__ == "__main__":
    main()
