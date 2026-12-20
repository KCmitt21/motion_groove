from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from musician_interaction.audio import AudioFeatures
from musician_interaction.cli import build_parser
from musician_interaction.face import FaceHeadPoseEstimator, infer_pose_guided_faces, pose_face_roi
from musician_interaction.features import (
    lagged_correlation, performer_cross_correlations, positions_to_motion,
    upper_body_motion_from_3d, upper_body_motion_from_keypoints,
)
from musician_interaction.gaze import classify_gaze_detailed
from musician_interaction.head_direction import (
    head_direction_summary, head_direction_timeline, mutual_facing_timeline,
    partner_orientation_intervals, reclassify_reference_angles, unknown_reason_summary,
)
from musician_interaction.laeo import (
    angle_degrees, fuse_close_reference_scores, laeo_metrics, smooth_laeo_scores,
)
from musician_interaction.pose import PerformerTracker
from musician_interaction.periodic_synchrony import (
    _morlet_cwt, _surrogate_cluster_test, _wavelet_coherence,
    build_signed_sway, musical_bands,
)
from musician_interaction.posthoc_calibration import (
    _triplet_translation_scales, estimate_shared_focal_length,
)
from musician_interaction.qc import estimate_sync_offsets
from musician_interaction.triangulation import reprojection_error, triangulate_dlt
from musician_interaction.types import HeadPose, InstrumentPose, PoseDetection
from musician_interaction.video import FPS, SynchronizedVideoReader, time_sec


class TimeAndVideoTests(unittest.TestCase):
    def test_exact_time_formula(self):
        self.assertEqual(time_sec(0), 0.0)
        self.assertAlmostEqual(time_sec(30000), 1001.0)

    def test_reader_stops_at_shortest(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for name, count in (("a", 4), ("b", 3), ("c", 5)):
                path = Path(directory) / f"{name}.avi"
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (32, 24))
                for idx in range(count):
                    writer.write(np.full((24, 32, 3), idx, np.uint8))
                writer.release()
                paths[name] = path
            with SynchronizedVideoReader(paths) as reader:
                batches = list(reader.frames())
            self.assertEqual(len(batches), 3)
            self.assertEqual([item[0] for item in batches], [0, 1, 2])

    def test_reader_starts_at_requested_frame_and_applies_relative_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (32, 24)
            )
            for idx in range(5):
                writer.write(np.full((24, 32, 3), idx * 20, np.uint8))
            writer.release()
            with SynchronizedVideoReader({"camera": path}) as reader:
                batches = list(reader.frames(max_frames=2, start_frame=2))
            self.assertEqual([item[0] for item in batches], [2, 3])
            self.assertAlmostEqual(batches[0][1], time_sec(2))

    def test_run_command_start_seconds_defaults_to_zero(self):
        parser = build_parser()
        default = parser.parse_args(["run"])
        selected = parser.parse_args(["run", "--start-seconds", "12.5"])
        self.assertEqual(default.start_seconds, 0.0)
        self.assertEqual(selected.start_seconds, 12.5)


class TrackingTests(unittest.TestCase):
    @staticmethod
    def detection(x: float) -> PoseDetection:
        points = np.tile([x, 50.0], (17, 1))
        return PoseDetection(points, np.ones(17))

    def test_initial_semantic_order_and_temporal_assignment(self):
        tracker = PerformerTracker(["bassist", "guitarist"], ["bassist", "guitarist"], .3)
        first = tracker.assign([self.detection(80), self.detection(20)])
        self.assertEqual(first["bassist"].center[0], 20)
        second = tracker.assign([self.detection(77), self.detection(23)])
        self.assertEqual(second["bassist"].center[0], 23)


class FaceRoiTests(unittest.TestCase):
    @staticmethod
    def face_detection() -> PoseDetection:
        points = np.full((133, 2), np.nan)
        scores = np.zeros(133)
        points[23:27] = np.array([[90, 40], [110, 40], [90, 60], [110, 60]], dtype=float)
        scores[23:27] = 1.0
        return PoseDetection(points, scores)

    def test_roi_uses_wholebody_face_points_and_padding(self):
        roi = pose_face_roi(self.face_detection(), (100, 200, 3), .3, scale=2.5, min_size_px=20)
        self.assertEqual(roi, (75, 25, 125, 75))

    def test_model_axis_correction_makes_frontal_pose_neutral(self):
        yaw, pitch, roll = FaceHeadPoseEstimator._rotation_to_euler(
            FaceHeadPoseEstimator.MODEL_TO_CAMERA_AXES @ FaceHeadPoseEstimator.MODEL_TO_CAMERA_AXES
        )
        np.testing.assert_allclose([yaw, pitch, roll], [0, 0, 0], atol=1e-10)

    def test_roi_inference_retries_and_preserves_identity(self):
        class FakeEstimator:
            def __init__(self):
                self.calls = []

            def infer_roi(self, frame, roi, output_size):
                self.calls.append((roi, output_size))
                if len(self.calls) == 1:
                    return []
                x0, y0, x1, y1 = roi
                return [HeadPose(center=np.array([(x0 + x1) / 2, (y0 + y1) / 2]))]

        estimator = FakeEstimator()
        state = {}
        result = infer_pose_guided_faces(
            estimator,
            np.zeros((100, 200, 3), dtype=np.uint8),
            {"guitarist": self.face_detection()},
            .3,
            {"enabled": True, "scale": 2.5, "retry_scales": [3.5], "min_size_px": 20,
             "output_size": 256, "reuse_frames": 5},
            state,
        )
        self.assertIsNotNone(result["guitarist"])
        self.assertEqual(len(estimator.calls), 2)
        self.assertEqual(estimator.calls[0][1], 256)
        self.assertIn("guitarist", state)


class FeatureTests(unittest.TestCase):
    def test_velocity_does_not_bridge_missing_frame(self):
        table = pd.DataFrame([
            {"camera": "c", "performer": "p", "feature": "head", "frame_idx": 0, "time_sec": 0,
             "x": 0., "y": 0., "frame_width": 100, "frame_height": 100},
            {"camera": "c", "performer": "p", "feature": "head", "frame_idx": 1, "time_sec": 1,
             "x": 1., "y": 0., "frame_width": 100, "frame_height": 100},
            {"camera": "c", "performer": "p", "feature": "head", "frame_idx": 3, "time_sec": 3,
             "x": 3., "y": 0., "frame_width": 100, "frame_height": 100},
        ])
        result = positions_to_motion(table, 10)
        self.assertAlmostEqual(result.iloc[1]["speed_px_s"], 10)
        self.assertTrue(np.isnan(result.iloc[2]["speed_px_s"]))

    @staticmethod
    def torso_keypoints(camera: str, performer: str, scale: float,
                        displacement: float) -> pd.DataFrame:
        relative = {
            "left_shoulder": (-scale / 2, -scale / 2),
            "right_shoulder": (scale / 2, -scale / 2),
            "left_hip": (-scale / 2, scale / 2),
            "right_hip": (scale / 2, scale / 2),
        }
        rows = []
        for frame_idx in range(3):
            for name, (x, y) in relative.items():
                rows.append({
                    "frame_idx": frame_idx, "time_sec": frame_idx / 10,
                    "camera": camera, "performer": performer, "keypoint": name,
                    "x": x + frame_idx * displacement, "y": y,
                    "score": .1 if frame_idx == 2 and name == "left_hip" else 1.0,
                })
        return pd.DataFrame(rows)

    def test_fixed_torso_points_and_body_scale_normalization(self):
        keypoints = pd.concat([
            self.torso_keypoints("small", "guitarist", 2.0, 1.0),
            self.torso_keypoints("large", "bassist", 4.0, 2.0),
        ], ignore_index=True)
        result = upper_body_motion_from_keypoints(
            keypoints, 10.0, {"small": (100, 100), "large": (100, 100)},
            score_threshold=.3,
            config={
                "minimum_body_scale_px": .1,
                "smoothing": {"method": "moving_average", "radius_frames": 0},
            },
        )
        frame_one = result[result["frame_idx"].eq(1)].sort_values("camera")
        np.testing.assert_allclose(frame_one["speed_norm_s"], [5.0, 5.0])
        frame_two = result[result["frame_idx"].eq(2)]
        self.assertFalse(frame_two["all_four_keypoints_valid"].any())
        self.assertTrue(frame_two["speed_norm_s"].isna().all())

    def test_3d_torso_motion_uses_body_scale(self):
        keypoints = self.torso_keypoints("unused", "guitarist", .2, .1).rename(
            columns={"x": "x_m", "y": "y_m"}
        )
        keypoints["z_m"] = 0.0
        keypoints = keypoints[keypoints["frame_idx"].lt(2)]
        result = upper_body_motion_from_3d(keypoints, 10.0, {
            "minimum_body_scale_m": .01,
            "smoothing": {"method": "moving_average", "radius_frames": 0},
        })
        self.assertAlmostEqual(result.loc[result["frame_idx"].eq(1), "speed_norm_s"].iloc[0], 5.0)

    def test_lag_sign(self):
        rng = np.random.default_rng(2)
        first = rng.normal(size=200)
        second = np.r_[np.full(3, np.nan), first[:-3]]
        result = lagged_correlation(first, second, 8)
        best = result.loc[result["correlation"].idxmax()]
        self.assertEqual(best["lag_frames"], 3)

    def test_performer_correlation_can_pair_synchronized_close_cameras(self):
        rng = np.random.default_rng(4)
        guitar = rng.normal(size=200)
        bass = np.r_[np.full(3, np.nan), guitar[:-3]]
        rows = []
        for frame_idx, value in enumerate(guitar):
            rows.append({
                "frame_idx": frame_idx, "camera": "guitar_close", "performer": "guitarist",
                "feature": "upper_body", "speed_norm_s": value,
            })
        for frame_idx, value in enumerate(bass):
            rows.append({
                "frame_idx": frame_idx, "camera": "bass_close", "performer": "bassist",
                "feature": "upper_body", "speed_norm_s": value,
            })
        result = performer_cross_correlations(pd.DataFrame(rows), 30.0, 0.25, {
            "label": "close_pair",
            "cameras": {"guitarist": "guitar_close", "bassist": "bass_close"},
        })
        best = result.loc[result["correlation"].idxmax()]
        self.assertEqual(best["lag_frames"], 3)
        self.assertEqual(best["guitarist_camera"], "guitar_close")
        self.assertEqual(best["bassist_camera"], "bass_close")

    def test_sync_qc_handles_empty_audio(self):
        empty = np.array([], dtype=float)
        audio = AudioFeatures(empty, empty, empty, empty, 48000)
        result = estimate_sync_offsets({"a": audio, "b": audio}, "a")
        self.assertEqual(len(result), 2)
        self.assertTrue(result["audio_offset_sec"].isna().all())


class PeriodicSynchronyTests(unittest.TestCase):
    def test_musical_bands_follow_tempo_and_meter(self):
        bands = musical_bands(120.0, {"beats_per_bar": 4, "band_relative_half_width": .1})
        self.assertAlmostEqual(bands[0]["center_hz"], .5)
        self.assertAlmostEqual(bands[1]["center_hz"], 2.0)
        self.assertAlmostEqual(bands[1]["low_hz"], 1.8)

    def test_morlet_phase_reports_known_bassist_delay(self):
        fps = 30.0
        times = np.arange(1800) / fps
        delay_sec = .1
        guitar = np.sin(2 * np.pi * 2.0 * times)
        bass = np.sin(2 * np.pi * 2.0 * (times - delay_sec))
        guitar_wavelet, scales = _morlet_cwt(guitar, fps, np.array([2.0]), 6.0)
        bass_wavelet, _ = _morlet_cwt(bass, fps, np.array([2.0]), 6.0)
        coherence, phase = _wavelet_coherence(guitar_wavelet, bass_wavelet, scales, {})
        interior = slice(200, -200)
        mean_phase = np.angle(np.mean(np.exp(1j * phase[0, interior])))
        self.assertGreater(float(np.median(coherence[0, interior])), .99)
        self.assertAlmostEqual(np.degrees(mean_phase), 72.0, places=1)

    def test_two_dimensional_depth_proxy_is_signed_and_scale_normalized(self):
        rows = []
        for performer, camera in (("guitarist", "guitar_close"), ("bassist", "bass_close")):
            for frame, scale in enumerate((100.0, 110.0, 90.0)):
                rows.append({
                    "frame_idx": frame, "time_sec": frame / 30,
                    "camera": camera, "performer": performer, "feature": "upper_body",
                    "body_scale_smoothed_px": scale, "body_scale_reference_px": 100.0,
                    "all_four_keypoints_valid": True,
                })
        result = build_signed_sway(pd.DataFrame(rows), pd.DataFrame(), 30.0, {
            "coordinate_source": "2d_common_axis", "fallback_2d_axis": "depth_proxy",
            "cameras": {"guitarist": "guitar_close", "bassist": "bass_close"},
        })
        guitar = result[result["performer"].eq("guitarist")].sort_values("frame_idx")
        np.testing.assert_allclose(guitar["signed_position"], [0.0, .1, -.1])
        self.assertEqual(guitar["axis"].iloc[0], "toward_camera_depth_proxy")

    def test_surrogate_cluster_test_detects_local_periodic_coupling(self):
        fps = 20.0
        times = np.arange(600) / fps
        rng = np.random.default_rng(7)
        guitar = rng.normal(0, .6, len(times))
        bass = rng.normal(0, .6, len(times))
        coupled = (times >= 8) & (times < 20)
        guitar[coupled] += 4 * np.sin(2 * np.pi * 1.5 * times[coupled])
        bass[coupled] += 4 * np.sin(2 * np.pi * 1.5 * (times[coupled] - .1))
        frequencies = np.geomspace(.5, 3.0, 24)
        guitar_wavelet, scales = _morlet_cwt(guitar, fps, frequencies, 6.0)
        bass_wavelet, _ = _morlet_cwt(bass, fps, frequencies, 6.0)
        _, _, significant, _, regions = _surrogate_cluster_test(
            guitar_wavelet, bass_wavelet, np.ones(len(times), dtype=bool),
            scales, frequencies,
            [{"band": "beat", "low_hz": 1.3, "high_hz": 1.7, "center_hz": 1.5}],
            fps, {"surrogate_count": 20, "minimum_shift_sec": 4, "random_seed": 1},
        )
        self.assertTrue(significant.any())
        self.assertTrue(any(region["significant"] for region in regions))

    def test_calibrated_3d_uses_anatomical_forward_axis(self):
        rows = []
        relative = {
            "left_shoulder": (-.2, 1.0, 0.0), "right_shoulder": (.2, 1.0, 0.0),
            "left_hip": (-.2, 0.0, 0.0), "right_hip": (.2, 0.0, 0.0),
        }
        for performer in ("guitarist", "bassist"):
            for frame in range(20):
                translation = frame * .01
                for keypoint, (x, y, z) in relative.items():
                    rows.append({
                        "frame_idx": frame, "time_sec": frame / 30,
                        "performer": performer, "keypoint": keypoint,
                        "x_m": x, "y_m": y, "z_m": z + translation,
                    })
        result = build_signed_sway(pd.DataFrame(), pd.DataFrame(rows), 30.0, {
            "coordinate_source": "auto", "minimum_body_scale_m": .01,
            "smoothing_sigma_frames": .01,
        })
        guitar = result[result["performer"].eq("guitarist")].sort_values("frame_idx")
        self.assertEqual(guitar["signal_source"].iloc[0], "triangulated_3d")
        self.assertEqual(guitar["axis"].iloc[0], "anatomical_forward")
        self.assertGreater(np.corrcoef(guitar["signed_position"], np.arange(20))[0, 1], .99)


class GazeClassificationTests(unittest.TestCase):
    @staticmethod
    def pose(x: float = 0.0) -> PoseDetection:
        return PoseDetection(np.tile([x, 0.0], (17, 1)), np.ones(17))

    def test_wide_partner_uses_performer_reference_angle(self):
        config = {
            "reference_angles": {
                "cam_wide": {
                    "bassist": {
                        "partner": {
                            "yaw_deg": -40.0, "pitch_deg": 5.0,
                            "yaw_tolerance_deg": 20.0, "pitch_tolerance_deg": 10.0,
                        }
                    }
                }
            }
        }
        # The partner is on the right, which would produce the opposite sign in the old image-bearing method.
        head = HeadPose(yaw=-42.0, pitch=6.0, roll=0.0, center=np.array([0.0, 0.0]))
        label, score, reason = classify_gaze_detailed(
            head, self.pose(0), self.pose(100), InstrumentPose(), config, "cam_wide", "bassist"
        )
        self.assertEqual(label, "partner")
        self.assertGreater(score, 0.0)
        self.assertIsNone(reason)

    def test_reference_failure_and_pose_outlier_have_explicit_reasons(self):
        reference_config = {"reference_angles": {"cam_wide": {"bassist": {
            "partner": {"yaw_deg": -40.0, "pitch_deg": 0.0,
                        "yaw_tolerance_deg": 10.0, "pitch_tolerance_deg": 10.0}
        }}}}
        label, _, reason = classify_gaze_detailed(
            HeadPose(yaw=35.0, pitch=0.0, roll=0.0), self.pose(), self.pose(100),
            InstrumentPose(), reference_config, "cam_wide", "bassist",
        )
        self.assertEqual((label, reason), ("unknown", "outside_reference_tolerance"))

        quality_config = {"head_pose_quality": {"max_abs_pitch_deg": 75.0}}
        label, _, reason = classify_gaze_detailed(
            HeadPose(yaw=0.0, pitch=90.0, roll=0.0), self.pose(), None,
            InstrumentPose(), quality_config, "cam_wide", "bassist",
        )
        self.assertEqual((label, reason), ("unknown", "head_pose_angle_outlier"))

    def test_closest_reference_state_wins(self):
        config = {"reference_angles": {"cam_wide": {"bassist": {
            "partner": {"yaw_deg": -40.0, "pitch_deg": 0.0,
                        "yaw_tolerance_deg": 30.0, "pitch_tolerance_deg": 20.0},
            "forward": {"yaw_deg": -10.0, "pitch_deg": 0.0,
                        "yaw_tolerance_deg": 30.0, "pitch_tolerance_deg": 20.0},
        }}}}
        label, _, reason = classify_gaze_detailed(
            HeadPose(yaw=-14.0, pitch=1.0, roll=0.0), self.pose(), self.pose(100),
            InstrumentPose(), config, "cam_wide", "bassist",
        )
        self.assertEqual(label, "forward")
        self.assertIsNone(reason)


class LaeoTests(unittest.TestCase):
    @staticmethod
    def head(position, direction) -> HeadPose:
        return HeadPose(
            position_3d=np.asarray(position, dtype=float),
            gaze_direction_3d=np.asarray(direction, dtype=float),
        )

    def test_angle_and_mutual_score_use_partner_directions(self):
        head_a = self.head([0, 0, 0], [1, 0, 0])
        head_b = self.head([10, 0, 0], [-1, 0, 0])
        result = laeo_metrics(head_a, head_b, sigma_deg=25)
        self.assertAlmostEqual(angle_degrees([1, 0, 0], [0, 1, 0]), 90.0)
        self.assertAlmostEqual(result["theta_A"], 0.0)
        self.assertAlmostEqual(result["theta_B"], 0.0)
        self.assertAlmostEqual(result["p_A"], 1.0)
        self.assertAlmostEqual(result["p_B"], 1.0)
        self.assertAlmostEqual(result["laeo_score"], 1.0)

    def test_gaussian_probability_and_missing_pose(self):
        direction_60_deg = [0.5, np.sqrt(3) / 2, 0]
        result = laeo_metrics(
            self.head([0, 0, 0], direction_60_deg),
            self.head([1, 0, 0], [-1, 0, 0]),
            sigma_deg=30,
        )
        self.assertAlmostEqual(result["theta_A"], 60.0)
        self.assertAlmostEqual(result["p_A"], np.exp(-2.0))
        self.assertAlmostEqual(result["laeo_score"], np.exp(-2.0))
        self.assertTrue(np.isnan(laeo_metrics(None, None, 30)["laeo_score"]))

    def test_centered_smoothing_preserves_missing_track_boundaries(self):
        table = pd.DataFrame({
            "frame_idx": [0, 1, 2, 3, 4],
            "camera": ["wide"] * 5,
            "performer_A": ["a"] * 5,
            "performer_B": ["b"] * 5,
            "laeo_score": [0.0, 0.0, np.nan, 1.0, 1.0],
        })
        result = smooth_laeo_scores(
            table, {"method": "moving_average", "radius_frames": 1}
        )
        np.testing.assert_allclose(
            result["laeo_score_smoothed"].to_numpy(),
            [0.0, 0.0, np.nan, 1.0, 1.0],
            equal_nan=True,
        )

    def test_short_bounded_gaps_are_interpolated_before_smoothing(self):
        table = pd.DataFrame({
            "frame_idx": range(9),
            "camera": ["wide"] * 9,
            "performer_A": ["a"] * 9,
            "performer_B": ["b"] * 9,
            "laeo_score": [0.0, np.nan, np.nan, 0.6, np.nan, np.nan, np.nan, np.nan, 1.0],
        })
        result = smooth_laeo_scores(table, {
            "method": "moving_average", "radius_frames": 0, "max_gap_frames": 3,
        })
        np.testing.assert_allclose(
            result["laeo_score"].to_numpy(),
            [0.0, np.nan, np.nan, 0.6, np.nan, np.nan, np.nan, np.nan, 1.0],
            equal_nan=True,
        )
        np.testing.assert_allclose(
            result["laeo_score_interpolated"].to_numpy(),
            [0.0, 0.2, 0.4, 0.6, np.nan, np.nan, np.nan, np.nan, 1.0],
            equal_nan=True,
        )
        self.assertEqual(
            result["laeo_score_was_interpolated"].tolist(),
            [False, True, True, False, False, False, False, False, False],
        )
        np.testing.assert_allclose(
            result["laeo_score_smoothed"].to_numpy(),
            result["laeo_score_interpolated"].to_numpy(),
            equal_nan=True,
        )

    def test_short_gap_is_not_interpolated_across_missing_frame_numbers(self):
        table = pd.DataFrame({
            "frame_idx": [0, 2, 3],
            "camera": ["wide"] * 3,
            "performer_A": ["a"] * 3,
            "performer_B": ["b"] * 3,
            "laeo_score": [0.0, np.nan, 1.0],
        })
        result = smooth_laeo_scores(table, {
            "method": "moving_average", "radius_frames": 0, "max_gap_frames": 3,
        })
        self.assertTrue(np.isnan(result.loc[1, "laeo_score_interpolated"]))
        self.assertFalse(result.loc[1, "laeo_score_was_interpolated"])

    def test_close_track_is_smoothed_and_wide_is_used_as_fallback(self):
        wide = pd.DataFrame({
            "frame_idx": range(5),
            "timestamp": np.arange(5, dtype=float),
            "time_sec": np.arange(5, dtype=float),
            "camera": ["wide"] * 5,
            "performer_A": ["a"] * 5,
            "performer_B": ["b"] * 5,
            "theta_A": [30.0] * 5,
            "theta_B": [30.0] * 5,
            "p_A": [0.2] * 5,
            "p_B": [0.3] * 5,
            "laeo_score": [0.06] * 5,
        })
        heads = pd.DataFrame([
            {"frame_idx": frame, "camera": "a_close", "performer": "a",
             "yaw_deg": 10.0, "pitch_deg": 5.0,
             "unknown_reason": "head_pose_angle_outlier" if frame == 4 else None}
            for frame in range(1, 5)
        ])
        config = {
            "smoothing": {"method": "moving_average", "radius_frames": 0},
            "close_reference": {
                "enabled": True,
                "minimum_track_frames": 3,
                "smoothing": {"method": "moving_average", "radius_frames": 1},
                "performers": {
                    "a": {"camera": "a_close", "yaw_deg": 10.0, "pitch_deg": 5.0,
                          "sigma_yaw_deg": 10.0, "sigma_pitch_deg": 10.0},
                },
            },
        }
        result = fuse_close_reference_scores(wide, heads, config)
        self.assertEqual(result["p_A_source"].tolist(), ["wide", "blend", "blend", "blend", "wide"])
        self.assertEqual(result["p_B_source"].tolist(), ["wide"] * 5)
        wide_probability = np.exp(-(30.0 ** 2) / (2 * 25.0 ** 2))
        blended = np.sqrt(wide_probability)
        np.testing.assert_allclose(
            result["p_A"], [wide_probability, blended, blended, blended, wide_probability]
        )
        np.testing.assert_allclose(
            result["laeo_score"],
            [wide_probability ** 2, wide_probability * blended, wide_probability * blended,
             wide_probability * blended, wide_probability ** 2],
        )
        self.assertTrue(np.isnan(result.loc[4, "p_close_raw_A"]))

    def test_wide_outlier_is_excluded_before_fallback(self):
        wide = pd.DataFrame({
            "frame_idx": [0], "timestamp": [0.0], "time_sec": [0.0], "camera": ["wide"],
            "performer_A": ["a"], "performer_B": ["b"], "theta_A": [0.0], "theta_B": [0.0],
            "p_A": [1.0], "p_B": [1.0], "laeo_score": [1.0],
        })
        heads = pd.DataFrame([
            {"frame_idx": 0, "camera": "wide", "performer": "a", "yaw_deg": 0.0,
             "pitch_deg": 0.0, "unknown_reason": "head_pose_angle_outlier"},
            {"frame_idx": 0, "camera": "wide", "performer": "b", "yaw_deg": 0.0,
             "pitch_deg": 0.0, "unknown_reason": None},
        ])
        result = fuse_close_reference_scores(
            wide, heads, {"smoothing": {"method": "moving_average", "radius_frames": 0}}
        )
        self.assertEqual(result.loc[0, "p_A_source"], "missing")
        self.assertTrue(np.isnan(result.loc[0, "laeo_score"]))


class HeadDirectionReportTests(unittest.TestCase):
    @staticmethod
    def source_table() -> pd.DataFrame:
        rows = []
        directions = {
            0: ("partner", "partner"),
            1: ("partner", "forward"),
            2: ("unknown", "partner"),
        }
        for frame_idx, pair in directions.items():
            for performer, direction in zip(("bassist", "guitarist"), pair):
                detected = not (performer == "bassist" and frame_idx == 2)
                rows.append({
                    "frame_idx": frame_idx, "time_sec": frame_idx / 30,
                    "camera": "cam_wide", "performer": performer,
                    "yaw_deg": 0.0 if detected else np.nan,
                    "pitch_deg": 0.0 if detected else np.nan,
                    "roll_deg": 0.0 if detected else np.nan,
                    "face_score": 1.0 if detected else np.nan,
                    "gaze_target": direction, "gaze_score": 1.0 if detected else np.nan,
                })
        return pd.DataFrame(rows)

    def test_mutual_and_one_sided_partner_frames(self):
        timeline = head_direction_timeline(self.source_table())
        mutual = mutual_facing_timeline(timeline)
        self.assertEqual(mutual["mutual_facing"].tolist(), [True, False, False])
        self.assertEqual(mutual["one_sided_partner"].tolist(), [False, True, True])
        intervals = partner_orientation_intervals(mutual)
        self.assertEqual(intervals["orientation"].tolist(), ["mutual", "bassist_only", "guitarist_only"])

    def test_summary_contains_zero_count_direction_classes(self):
        timeline = head_direction_timeline(self.source_table())
        summary = head_direction_summary(timeline)
        bassist = summary[summary["performer"].eq("bassist")]
        self.assertEqual(set(bassist["head_direction"]), {
            "partner", "own_instrument", "forward", "downward", "unknown"
        })
        own = bassist[bassist["head_direction"].eq("own_instrument")].iloc[0]
        self.assertEqual(own["frames"], 0)

    def test_unknown_reason_is_preserved_and_summarized(self):
        source = self.source_table()
        source["unknown_reason"] = None
        source.loc[source["gaze_target"].eq("unknown"), "unknown_reason"] = "face_not_detected"
        timeline = head_direction_timeline(source)
        summary = unknown_reason_summary(timeline)
        selected = summary[
            summary["camera"].eq("cam_wide")
            & summary["performer"].eq("bassist")
            & summary["unknown_reason"].eq("face_not_detected")
        ].iloc[0]
        self.assertEqual(selected["frames"], 1)
        self.assertEqual(selected["percent_of_unknown_frames"], 100.0)

    def test_existing_head_table_can_be_reclassified_from_config(self):
        source = self.source_table()
        source.loc[
            source["performer"].eq("bassist") & source["frame_idx"].eq(1),
            ["yaw_deg", "pitch_deg", "roll_deg"],
        ] = [-42.0, 3.0, 0.0]
        config = {"reference_angles": {"cam_wide": {"bassist": {"partner": {
            "yaw_deg": -40.0, "pitch_deg": 2.0,
            "yaw_tolerance_deg": 10.0, "pitch_tolerance_deg": 10.0,
        }}}}}
        result = reclassify_reference_angles(source, config)
        selected = result[result["performer"].eq("bassist") & result["frame_idx"].eq(1)].iloc[0]
        self.assertEqual(selected["gaze_target"], "partner")
        self.assertTrue(pd.isna(selected["unknown_reason"]))


class TriangulationTests(unittest.TestCase):
    def test_dlt_and_reprojection(self):
        projections = {
            "a": np.array([[100, 0, 50, 0], [0, 100, 50, 0], [0, 0, 1, 0]], float),
            "b": np.array([[100, 0, 50, -100], [0, 100, 50, 0], [0, 0, 1, 0]], float),
        }
        expected = np.array([0.2, -0.1, 3.0])
        observations = {}
        for camera, matrix in projections.items():
            projected = matrix @ np.r_[expected, 1]
            observations[camera] = projected[:2] / projected[2]
        actual = triangulate_dlt(observations, projections)
        np.testing.assert_allclose(actual, expected, atol=1e-8)
        self.assertLess(reprojection_error(actual, observations["a"], projections["a"]), 1e-8)


class PosthocCalibrationTests(unittest.TestCase):
    @staticmethod
    def fundamental(intrinsic, rotation, translation):
        tx, ty, tz = translation
        skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]], float)
        return np.linalg.inv(intrinsic).T @ skew @ rotation @ np.linalg.inv(intrinsic)

    def test_shared_focal_is_recovered_from_essential_constraints(self):
        focal = 800.0
        intrinsic = np.array([[focal, 0, 800], [0, focal, 450], [0, 0, 1.0]])
        angle = np.radians(8.0)
        rotation = np.array([
            [np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ])
        fundamentals = {
            ("wide", "guitar"): self.fundamental(intrinsic, rotation, np.array([1., .1, .05])),
            ("wide", "bass"): self.fundamental(intrinsic, rotation.T, np.array([-.8, .15, .1])),
        }
        actual, _, mismatch = estimate_shared_focal_length(
            fundamentals,
            {camera: (1600, 900) for camera in ("wide", "guitar", "bass")},
            {"horizontal_fov_prior_deg": 90.0, "focal_prior_weight": 1e-4},
        )
        self.assertAlmostEqual(actual, focal, delta=5.0)
        self.assertLess(mismatch, 1e-6)

    def test_three_view_points_align_pairwise_baseline_scales(self):
        focal = 800.0
        intrinsic = np.array([[focal, 0, 800], [0, focal, 450], [0, 0, 1.0]])
        poses = {
            ("wide", "guitar"): (np.eye(3), np.array([-1.0, 0.0, 0.0])),
            ("wide", "bass"): (np.eye(3), np.array([1.0, 0.0, 0.0])),
        }
        rows = []
        points = [np.array([x, y, z]) for x, y, z in (
            (-.5, -.2, 5.), (0., .1, 6.), (.4, -.1, 7.), (.8, .2, 8.), (-.7, .3, 9.)
        )]

        def project(point, translation):
            value = intrinsic @ (point + translation)
            return value[:2] / value[2]

        for index, point in enumerate(points):
            wide = project(point, np.zeros(3))
            guitar = project(point, np.array([-1., 0., 0.]))
            # The bass camera's actual baseline is twice its unit translation.
            bass = project(point, np.array([2., 0., 0.]))
            for camera, close in (("guitar", guitar), ("bass", bass)):
                rows.append({
                    "camera_a": "wide", "camera_b": camera, "frame_idx": index,
                    "feature_a_idx": index, "fundamental_inlier": True,
                    "x_a": wide[0], "y_a": wide[1], "x_b": close[0], "y_b": close[1],
                })
        scales, count, mad = _triplet_translation_scales(
            "wide", ["guitar", "bass"], poses,
            {camera: intrinsic for camera in ("wide", "guitar", "bass")},
            pd.DataFrame(rows), 4,
        )
        self.assertEqual(count, 5)
        self.assertAlmostEqual(scales["bass"], 2.0, places=6)
        self.assertLess(mad, 1e-8)


if __name__ == "__main__":
    unittest.main()
