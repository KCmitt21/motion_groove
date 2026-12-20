from __future__ import annotations

import unittest

import cv2
import numpy as np
import pandas as pd

from musician_interaction.features import all_performer_cross_correlations
from musician_interaction.person_tracking import RoleTracker
from musician_interaction.types import PoseDetection


def scene(people):
    frame = np.zeros((300, 600, 3), dtype=np.uint8)
    detections = []
    for x, color in people:
        points = np.tile([float(x), 150.], (17, 1))
        points[[5, 6, 11, 12]] = [[x - 15, 100], [x + 15, 100], [x - 15, 190], [x + 15, 190]]
        box = np.array([x - 20, 80, x + 20, 210], dtype=float)
        cv2.rectangle(frame, (x - 20, 80), (x + 20, 210), color, -1)
        detections.append(PoseDetection(points, np.ones(17), box))
    return frame, detections


class RoleTrackingTests(unittest.TestCase):
    def test_partial_initial_detections_are_not_assigned_wrong_roles(self):
        tracker = RoleTracker(["a", "b", "c", "d"], 30)
        frame, detections = scene([(100, (0, 0, 255)), (300, (0, 255, 0))])
        self.assertTrue(all(value is None for value in tracker.assign(detections, frame, 0).values()))

    def test_crossing_preserves_identity_with_appearance_and_motion(self):
        tracker = RoleTracker(["a", "b"], 30)
        for index, (a, b) in enumerate(((100, 500), (180, 420), (260, 340), (340, 260), (420, 180))):
            frame, detections = scene([(a, (0, 0, 255)), (b, (0, 255, 0))])
            assigned = tracker.assign(list(reversed(detections)), frame, index)
            self.assertIs(assigned["a"], detections[0])
            self.assertIs(assigned["b"], detections[1])

    def test_missing_person_does_not_take_other_persons_detection(self):
        tracker = RoleTracker(["a", "b"], 30)
        frame, detections = scene([(100, (0, 0, 255)), (500, (0, 255, 0))])
        tracker.assign(detections, frame, 0)
        frame, detections = scene([(480, (0, 255, 0))])
        assigned = tracker.assign(detections, frame, 1)
        self.assertIsNone(assigned["a"])
        self.assertIs(assigned["b"], detections[0])

    def test_ambiguous_identical_detections_remain_missing(self):
        tracker = RoleTracker(["a", "b"], 30)
        frame, detections = scene([(200, (0, 0, 255)), (400, (0, 0, 255))])
        tracker.assign(detections, frame, 0)
        frame, detections = scene([(299, (0, 0, 255)), (301, (0, 0, 255))])
        assigned = tracker.assign(detections, frame, 1)
        self.assertTrue(all(value is None for value in assigned.values()))

    def test_anchor_and_later_correction_override_left_to_right(self):
        tracker = RoleTracker(["a", "b"], 30, {"anchors": [
            {"frame_idx": 0, "regions": {"b": [0, 0, .4, 1], "a": [.6, 0, .4, 1]}},
            {"frame_idx": 2, "regions": {"a": [0, 0, .4, 1], "b": [.6, 0, .4, 1]}},
        ]})
        frame, detections = scene([(100, (0, 0, 255)), (500, (0, 255, 0))])
        self.assertIs(tracker.assign(detections, frame, 0)["a"], detections[1])
        self.assertIs(tracker.assign(detections, frame, 2)["a"], detections[0])
        self.assertEqual(tracker.tracks["a"].epoch, 1)
        self.assertEqual(tracker.scene_id, 2)

    def test_reacquisition_after_gap_creates_new_identity_segment(self):
        tracker = RoleTracker(["a", "b"], 30)
        frame, detections = scene([(100, (0, 0, 255)), (500, (0, 255, 0))])
        tracker.assign(detections, frame, 0)
        tracker.assign([], frame, 1)
        assigned = tracker.assign(detections, frame, 60)
        self.assertIs(assigned["a"], detections[0])
        self.assertEqual(tracker.tracks["a"].epoch, 1)

    def test_scene_cut_invalidates_motion_continuity(self):
        tracker = RoleTracker(["a", "b"], 30, {"scene_cut_threshold": .1})
        frame, detections = scene([(100, (0, 0, 255)), (500, (0, 255, 0))])
        tracker.assign(detections, frame, 0)
        # Change the background without changing the torso appearance.
        changed = frame.copy()
        changed[np.all(frame == 0, axis=2)] = 255
        assigned = tracker.assign(detections, changed, 1)
        self.assertIs(assigned["a"], detections[0])
        self.assertEqual(tracker.scene_id, 1)
        self.assertEqual(tracker.tracks["a"].epoch, 1)


class AllPairCorrelationTests(unittest.TestCase):
    def motion(self):
        random = np.random.default_rng(12)
        a = random.normal(size=120)
        signals = {"vocalist": a, "guitarist": np.r_[np.nan, np.nan, np.nan, a[:-3]],
                   "bassist": -a, "drummer": np.ones(120)}
        return pd.DataFrame([
            {"frame_idx": i, "time_sec": i / 30, "camera": "single", "performer": role,
             "feature": "upper_body", "speed_norm_s": value, "scene_id": 0}
            for role, values in signals.items() for i, value in enumerate(values)
        ])

    def test_all_six_pairs_lag_direction_and_constant_signal(self):
        roles = ["vocalist", "guitarist", "bassist", "drummer"]
        result = all_performer_cross_correlations(self.motion(), 30, .2, roles, dict.fromkeys(roles, "single"))
        self.assertEqual(result.camera.nunique(), 6)
        pair = result[result.camera.eq("vocalist__guitarist")]
        peak = pair.loc[pair.correlation.idxmax()]
        self.assertEqual(peak.lag_frames, 3)
        self.assertAlmostEqual(peak.correlation, 1.)
        self.assertTrue(result[result.performer_b.eq("drummer")].correlation.isna().all())
        inverse = result[result.camera.eq("vocalist__bassist") & result.lag_frames.eq(0)].iloc[0]
        self.assertAlmostEqual(inverse.correlation, -1.)

    def test_scene_boundaries_excluded_and_missing_frames_not_compressed(self):
        motion = self.motion()
        motion.loc[motion.frame_idx.ge(60), "scene_id"] = 1
        motion.loc[motion.performer.eq("bassist") & motion.frame_idx.eq(10), "speed_norm_s"] = np.nan
        roles = ["vocalist", "bassist"]
        result = all_performer_cross_correlations(motion, 30, .1, roles, dict.fromkeys(roles, "single"))
        zero = result[result.lag_frames.eq(0)].iloc[0]
        shifted = result[result.lag_frames.eq(3)].iloc[0]
        self.assertEqual(zero.n_samples, 119)
        self.assertEqual(shifted.n_samples, 113)  # edges, 3 cross-scene pairs and one missing pair

    def test_completely_missing_role_still_has_all_pair_rows(self):
        motion = self.motion()
        motion = motion[~motion.performer.eq("drummer")]
        roles = ["vocalist", "guitarist", "bassist", "drummer"]
        result = all_performer_cross_correlations(motion, 30, .1, roles, dict.fromkeys(roles, "single"))
        self.assertEqual(result.camera.nunique(), 6)
        self.assertTrue(result[result.performer_b.eq("drummer")].n_samples.eq(0).all())


if __name__ == "__main__":
    unittest.main()
