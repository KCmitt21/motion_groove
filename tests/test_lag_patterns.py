from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from analyze_lag_patterns import write_results
from musician_interaction.lag_pattern_corpus import analyze_song
from musician_interaction.lag_patterns import (
    PatternSettings, detection_runs, periodic_columns, phase_summary,
)


class LagPatternTests(unittest.TestCase):
    def test_period_detection_checks_alternating_sign_and_spacing(self):
        lags = np.arange(-60, 61) / 30
        periods = np.array([0.48, 1.07, 1.85])
        offsets = np.array([0.06, -0.23, 0.38])
        periodic = 0.48 * np.cos(2 * np.pi * (lags - offsets[:, None]) / periods[:, None])
        positive = np.cos(2 * np.pi * lags) * 0.25 + 0.5
        single_lobe = 0.7 * np.exp(-lags ** 2 / .25) - 0.3
        irregular = np.interp(lags, [-2, -1.7, -1.3, -1.0, .3, .85, 1.75, 2],
                              [0, .6, -.6, .6, -.6, .6, -.6, 0])
        curves = np.vstack([periodic, positive, single_lobe, irregular, periodic[0], periodic[0] * .2])
        output = periodic_columns(curves, lags, np.arange(len(curves)) != 6, PatternSettings())
        np.testing.assert_allclose(output.period[:3], periods, atol=.035, rtol=0)
        np.testing.assert_allclose(output.phase[:3] * output.period[:3] / (2 * np.pi), offsets, atol=.025)
        self.assertTrue(np.isnan(output.period[3:]).all())

    def test_runs_split_at_missing_columns_scene_changes_and_period_changes(self):
        times = np.arange(9) * .2
        mask = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
        scene = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
        periods = np.array([1, 1, np.nan, 1, 1, 1, 1.5, 1.5, 1.5])
        settings = replace(PatternSettings(), min_duration_sec=.4)
        runs = detection_runs(mask, times, .2, settings, scene, periods)
        self.assertEqual([run.tolist() for run in runs], [[0, 1], [3, 4], [6, 7, 8]])

    def test_phase_wrap_and_single_column(self):
        phase = phase_summary(np.radians([176, -176, 178, -178]), 1., .2, 45.)
        self.assertGreater(phase["phase_resultant_length"], .99)
        self.assertAlmostEqual(abs(phase["phase_mean_deg"]), 180.)
        self.assertAlmostEqual(phase["phase_stable_span_sec"], .8)
        singleton = phase_summary(np.radians([30]), 1., .2, 45.)
        self.assertTrue(np.isnan(singleton["phase_resultant_length"]))
        self.assertTrue(np.isnan(singleton["phase_stable_span_sec"]))

    def test_song_export_preserves_coverage_and_beat_period(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            song = root / "001_test"
            directory = song / "time_lag_correlation"
            directory.mkdir(parents=True)
            tables = song / "tables"
            tables.mkdir()
            lags = np.arange(-60, 61) / 30
            times = 4.5 + np.arange(9) * .2
            r = np.zeros((len(times), len(lags)))
            r[:2] = .4
            r[3:7] = .48 * np.cos(2 * np.pi * (lags - .14))
            r[7] = .35
            counts = np.full(r.shape, 150)
            counts[5, 60] = 119
            pd.DataFrame({
                "lag_sec": np.repeat(lags, len(times)), "window_center_sec": np.tile(times, len(lags)),
                "correlation": r.T.ravel(), "n_samples": counts.T.ravel(),
            }).sample(frac=1, random_state=2).to_csv(directory / "a__b.csv", index=False)
            available = {
                "performer_a": "a", "performer_b": "b", "status": "ok",
                "shape": [len(lags), len(times)], "csv": "a__b.csv", "png": "a__b.png",
            }
            missing = dict(available, performer_b="c", status="insufficient_data", csv="a__c.csv", png="a__c.png")
            (directory / "metadata.json").write_text(json.dumps({
                "fps": 30, "window_frames": 150, "hop_frames": 6, "minimum_valid_pairs": 20,
                "analysis_start_sec": 0, "analysis_end_sec": 10,
                "cameras": {"a": "cam", "b": "cam", "c": "cam"}, "pairs": [available, missing],
            }))
            frames = np.arange(300)
            pd.concat([
                pd.DataFrame({
                    "frame_idx": frames, "camera": "cam", "performer": name, "feature": "upper_body",
                    "speed_norm_s": np.exp(frames / 120), "scene_id": 1, "identity_epoch": 0,
                    "x_smoothed": frames * (name == "b"), "y_smoothed": frames * (name == "a"),
                })
                for name in ("a", "b")
            ]).to_csv(tables / "motion_features.csv", index=False)
            settings = PatternSettings()
            result = analyze_song(song, settings, override_bpm=120)
            self.assertEqual(result["pairs"][0]["eligible_windows"], 8)
            self.assertEqual(result["pairs"][1]["eligible_windows"], 0)
            self.assertTrue(np.isnan(result["pairs"][1]["red_fraction"]))
            self.assertAlmostEqual(sum(row["eligible_sec"] for row in result["contexts"]), 1.6)
            self.assertAlmostEqual(sum(row["red_sec"] for row in result["contexts"]), .6)
            output = root / "out"
            write_results(output, root, settings, [result])
            intervals = pd.read_csv(output / "intervals.csv")
            self.assertEqual(intervals.pattern.tolist(), ["red", "periodic", "periodic", "red"])
            self.assertEqual(intervals.n_windows.tolist(), [2, 2, 1, 1])
            self.assertEqual(intervals.motion_context.iloc[0], "both_speed_up")
            self.assertAlmostEqual(intervals.vertical_displacement_share_a.iloc[0], 1)
            self.assertAlmostEqual(intervals.vertical_displacement_share_b.iloc[0], 0)
            self.assertTrue(intervals.phase_stable_span_sec.iloc[1] > 0)
            self.assertTrue(np.isnan(intervals.phase_stable_span_sec.iloc[2]))
            beats = pd.read_csv(output / "periodic_beats.csv")
            self.assertEqual(len(beats), 1)
            self.assertEqual(beats.beat_class.iloc[0], 2)
            self.assertAlmostEqual(beats.fraction_periodic_time.iloc[0], 1.)


if __name__ == "__main__":
    unittest.main()
