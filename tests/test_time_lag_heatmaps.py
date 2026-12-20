from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml

from plot_time_lag_correlations import (
    centered_speed, normalized_axis_speeds, plot_pipeline_results, sliding_correlations,
)
from scripts.analyze_upper_body import analysis_interval


class AnalysisIntervalTests(unittest.TestCase):
    def test_default_duration_and_offset(self):
        self.assertEqual(analysis_interval(236.5), (0., 60.))
        self.assertEqual(analysis_interval(236.5, start=30), (30, 90))
        self.assertEqual(analysis_interval(236.5, start=30, max_seconds=15), (30, 45))

    def test_explicit_end_full_and_tail_exclusion(self):
        self.assertEqual(analysis_interval(236.5, start=3, end=220), (3, 220))
        self.assertEqual(analysis_interval(236.5, start=3, full=True), (3, 236.5))
        self.assertEqual(analysis_interval(236.5, start=3, trim_end=14), (3, 222.5))
        self.assertEqual(analysis_interval(20, start=15), (15, 20))

    def test_invalid_or_empty_intervals(self):
        for parameters in ({"start": -1}, {"start": 100}, {"start": 10, "end": 10},
                           {"end": 101}, {"trim_end": 101}, {"start": float("nan")}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                analysis_interval(100, **parameters)


class SlidingHeatmapTests(unittest.TestCase):
    def test_known_positive_lag_and_window_edges(self):
        first = np.random.default_rng(9).normal(size=120)
        second = np.r_[np.full(3, np.nan), first[:-3]]
        starts, lags, corr, counts = sliding_correlations(first, second, 30, 10, 5)
        row = np.flatnonzero(lags == 3)[0]
        self.assertAlmostEqual(corr[row, 0], 1.)
        self.assertEqual(counts[row, 0], 30)
        self.assertTrue(np.isnan(corr[lags == -1, 0]).all())
        self.assertTrue(np.isnan(corr[row, -1]))

    def test_missing_pairs_constant_values_and_scene_boundaries(self):
        signal = np.arange(90, dtype=float)
        other = signal.copy()
        other[5] = np.nan
        scenes = np.r_[np.zeros(45), np.ones(45)]
        starts, lags, corr, counts = sliding_correlations(
            signal, other, 30, 10, 2, first_scenes=scenes, second_scenes=scenes)
        zero = np.flatnonzero(lags == 0)[0]
        self.assertEqual(counts[zero, 0], 29)
        self.assertAlmostEqual(corr[zero, 0], 1.)
        self.assertTrue(np.isnan(corr[zero, np.flatnonzero(starts == 20)[0]]))
        _, _, constant, _ = sliding_correlations(signal, np.ones(90), 30, 10, 2)
        self.assertTrue(np.isnan(constant).all())

    def test_axis_speeds_resolve_magnitude_without_bridging_gaps(self):
        frames = pd.DataFrame({
            "x_smoothed": [0., 3., 3., 4., 8., 8., 100., 100.],
            "y_smoothed": [0., -4., -4., 1., 6., 3., 100., 105.],
            "speed_norm_s": [np.nan, 2.5, 0., 1., 12., 1.2, 10., np.nan],
            "scene_id": [0, 0, 0, 0, 0, 0, 1, 1], "x": 0., "y": 0.,
        }).drop(index=3).reindex(range(8))
        expected = [[np.nan, np.nan], [1.5, 2.], [0., 0.], [np.nan, np.nan],
                    [np.nan, np.nan], [0., 1.2], [np.nan, np.nan], [np.nan, np.nan]]
        np.testing.assert_allclose(normalized_axis_speeds(frames), expected)
        legacy = frames.drop(columns=["x", "y"]).rename(columns={"x_smoothed": "x", "y_smoothed": "y"})
        np.testing.assert_allclose(normalized_axis_speeds(legacy), expected)

    def test_speed_is_centered_over_finite_magnitudes(self):
        components = np.array([[3., 4.], [np.nan, 2.], [0., 0.], [0., 1.], [np.inf, 0.]])
        np.testing.assert_allclose(centered_speed(components), [3., np.nan, -2., -1., np.nan])
        self.assertTrue(np.isnan(centered_speed(components[[1, 4]])).all())

    def create_results(self, root: Path, roles: list[str]):
        tables = root / "tables"
        tables.mkdir()
        random = np.random.default_rng(5)
        records = []
        for role in roles:
            values = random.normal(size=120) if role != "drummer" else np.ones(120)
            for index, value in enumerate(values):
                records.append({"frame_idx": 300 + index, "time_sec": (300 + index) * 1001 / 30000,
                                "camera": "single", "performer": role, "feature": "upper_body",
                                "speed_norm_s": value, "scene_id": 0})
        pd.DataFrame(records).to_csv(tables / "motion_features.csv", index=False)
        (root / "analysis_config.yaml").write_text(yaml.safe_dump({"analysis": {
            "max_lag_sec": .1, "performer_cross_correlation": {
                "performers": roles, "cameras": dict.fromkeys(roles, "single")}}}))
        (root / "input_metadata.json").write_text(json.dumps({"analysis_start_sec": 10., "analysis_end_sec": 14.1}))

    def test_all_six_pngs_csvs_and_original_video_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_results(root, ["bassist", "vocalist", "drummer", "guitarist"])
            paths = plot_pipeline_results(root, 1., .2)
            self.assertEqual(len(paths), 6)
            self.assertTrue(all(path.stat().st_size > 1000 for path in paths))
            output = root / "time_lag_correlation"
            self.assertEqual(len(list(output.glob("*.csv"))), 6)
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["analysis_start_sec"], 10.)
            self.assertEqual(len(metadata["pairs"]), 6)
            self.assertEqual(sum(pair["status"] == "insufficient_data" for pair in metadata["pairs"]), 3)
            data = pd.read_csv(output / "bassist__vocalist_time_lag_correlation.csv")
            valid = data[data.correlation.notna()]
            self.assertGreater(valid.window_center_sec.min(), 10.)
            self.assertTrue(valid.first_window_start_sec.ge(10).all())
            self.assertTrue((valid.second_window_start_sec + metadata["actual_window_sec"]).le(14.1).all())

    def test_interval_shorter_than_window_still_outputs_explicit_empty_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_results(root, ["bassist", "vocalist"])
            paths = plot_pipeline_results(root, 10., .2)
            self.assertEqual(len(paths), 1)
            self.assertTrue(paths[0].is_file())
            self.assertTrue(pd.read_csv(paths[0].with_suffix(".csv")).empty)
            metadata = json.loads((root / "time_lag_correlation/metadata.json").read_text())
            self.assertEqual(metadata["pairs"][0]["status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
