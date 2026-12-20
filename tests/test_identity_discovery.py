from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

from musician_interaction.features import all_performer_cross_correlations
from musician_interaction.identity_discovery import (
    Candidate, clean_detections, discover_identities, make_identity_document,
    sample_indices, select_candidate,
)
from musician_interaction.instrument_roles import InstrumentDetection, frame_role_scores, summarize_roles
from musician_interaction.person_tracking import RoleTracker
from musician_interaction.types import PoseDetection
from musician_interaction.video import FPS
from scripts import analyze_upper_body


def detections(count: int, width: int = 640) -> list[PoseDetection]:
    people = []
    for index in range(count):
        x = (index + .5) * width / count
        points = np.tile([x, 150.], (17, 1))
        points[[5, 6, 11, 12]] = [[x - 15, 110], [x + 15, 110], [x - 15, 180], [x + 15, 180]]
        people.append(PoseDetection(points, np.full(17, .9), np.array([x - 25, 60, x + 25, 240])))
    return people


class IdentityDiscoveryTests(unittest.TestCase):
    def test_repeated_count_ignores_one_frame_false_extra_person(self):
        candidates = [Candidate(i, detections(n), 640, 360) for i, n in enumerate([2, 4, 5, 4, 2])]
        selected, diagnostics = select_candidate(candidates)
        self.assertEqual(len(selected.detections), 4)
        self.assertEqual(selected.frame_idx, 1)
        self.assertEqual(diagnostics["count_support_samples"], 2)

    def test_earliest_complete_torso_frame_and_explicit_count(self):
        partial = detections(4)
        partial[0].scores[11:13] = .1
        candidates = [Candidate(0, partial, 640, 360), Candidate(2, detections(4), 640, 360),
                      Candidate(6, detections(3), 640, 360)]
        self.assertEqual(select_candidate(candidates, 4)[0].frame_idx, 2)
        self.assertEqual(len(select_candidate(candidates, 3)[0].detections), 3)
        with self.assertRaisesRegex(ValueError, "5人"):
            select_candidate(candidates, 5)

    def test_no_detected_people_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "検出できません"):
            select_candidate([Candidate(0, [], 640, 360)])

    def test_duplicates_and_low_confidence_detections_are_filtered(self):
        people = detections(2)
        bad = PoseDetection(np.zeros((17, 2)), np.full(17, .05), np.array([0, 0, 10, 10]))
        self.assertEqual(len(clean_detections(people + [people[0], bad], 640, 360)), 2)

    def test_document_orders_people_normalizes_regions_and_supports_role_names(self):
        candidate = Candidate(90, list(reversed(detections(3))), 640, 360)
        anonymous = make_identity_document(candidate)
        self.assertEqual(anonymous["performers"], ["performer_01", "performer_02", "performer_03"])
        regions = list(anonymous["anchors"][0]["regions"].values())
        self.assertLess(regions[0][0], regions[1][0])
        for x, y, w, h in regions:
            self.assertTrue(0 <= x < x + w <= 1 and 0 <= y < y + h <= 1)
        named = make_identity_document(candidate, ["singer", "keys", "drums"])
        self.assertEqual(named["label_source"], "user_supplied_left_to_right")
        with self.assertRaises(ValueError):
            make_identity_document(candidate, ["guitarist", "bassist"])

    def test_sampling_uses_original_time_and_includes_end_for_small_budget(self):
        for budget in (2, 3, 32):
            indices = sample_indices(300, 900, budget)
            self.assertEqual(indices[0], 300)
            self.assertEqual(indices[-1], 900)
            self.assertLessEqual(len(indices), budget)
            self.assertTrue(np.all(np.diff(indices) > 0))

    def test_video_discovery_one_two_three_five_people_and_all_pair_counts(self):
        class Estimator:
            def __init__(self, count):
                self.count = count

            def infer(self, frame):
                return detections(self.count)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "sample.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (640, 360))
            self.assertTrue(writer.isOpened())
            frame = np.full((360, 640, 3), 100, dtype=np.uint8)
            for _ in range(40):
                writer.write(frame)
            writer.release()
            for count in (1, 2, 3, 5):
                with self.subTest(count=count):
                    preview = root / f"preview_{count}.png"
                    document = discover_identities(video, Estimator(count), .2, 1., sample_count=8, preview_path=preview)
                    roles = document["performers"]
                    self.assertEqual(len(roles), count)
                    self.assertTrue(preview.is_file())
                    event = document["anchors"][0]
                    self.assertGreaterEqual(event["time_sec"], .2)
                    tracker = RoleTracker(roles, float(FPS), {"anchors": [event]})
                    assigned = tracker.assign(detections(count), frame, event["frame_idx"])
                    self.assertTrue(all(person is not None for person in assigned.values()))
                    motion = pd.DataFrame([
                        {"frame_idx": i, "camera": "single", "performer": role,
                         "feature": "upper_body", "speed_norm_s": np.sin(i / 5 + j)}
                        for j, role in enumerate(roles) for i in range(40)])
                    correlations = all_performer_cross_correlations(
                        motion, float(FPS), .1, roles, dict.fromkeys(roles, "single"))
                    self.assertEqual(correlations.camera.nunique(), len(list(combinations(roles, 2))))

    def test_repeated_instrument_roles_and_secondary_vocal_in_discovery(self):
        class Estimator:
            def infer(self, frame):
                people = detections(4)
                for person in people:
                    person.keypoints[0, 1] = 85
                return people[::-1]

        class Detector:
            model_name = "test"

            def infer(self, frame):
                return [
                    InstrumentDetection("guitarist", np.array([55, 140, 105, 170]), .85),
                    InstrumentDetection("guitarist", np.array([215, 140, 265, 170]), .8),
                    InstrumentDetection("vocalist", np.array([75, 80, 85, 95]), .9),
                    InstrumentDetection("keyboardist", np.array([365, 140, 435, 170]), .85),
                ]

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "sample.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), float(FPS), (640, 360))
            self.assertTrue(writer.isOpened())
            for _ in range(40):
                writer.write(np.full((360, 640, 3), 100, dtype=np.uint8))
            writer.release()
            document = discover_identities(video, Estimator(), 0., 1., sample_count=8,
                                           instrument_detector=Detector())
        expected = ["guitarist_01", "guitarist_02", "keyboardist", "performer_04"]
        self.assertEqual(document["performers"], expected)
        self.assertEqual(list(document["anchors"][0]["regions"]), expected)
        self.assertEqual(document["instrument_roles"]["guitarist_01"]["roles"], ["guitarist", "vocalist"])
        self.assertEqual(document["instrument_roles"]["performer_04"]["primary"], "unknown")
        self.assertGreaterEqual(len(document["discovery"]["instrument_role_frames"]), 2)

    def test_ambiguous_or_one_frame_evidence_remains_unknown(self):
        names, metadata = summarize_roles({
            "performer_01": [{"guitarist": .6, "bassist": .59, "vocalist": .7}] * 4,
            "performer_02": [{"drummer": .8}, {}, {}, {}],
        })
        self.assertEqual(names, ["performer_01", "performer_02"])
        self.assertTrue(all(item["primary"] == "unknown" for item in metadata.values()))
        self.assertEqual(metadata["performer_01"]["roles"], ["vocalist"])
        person = detections(1)[0]
        absent = InstrumentDetection("vocalist", np.array([20, 20, 30, 30]), .99)
        self.assertEqual(frame_role_scores({"performer_01": person}, [absent]), {"performer_01": {}})


class BatchAnalysisTests(unittest.TestCase):
    def test_discovery_and_batch_status_with_a_failed_video(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            movie = parent / "movie"
            (movie / "nested").mkdir(parents=True)
            sources = [movie / "a.mp4", movie / "nested" / "a.MOV"]
            for path in [*sources, movie / "notes.txt", movie / ".partial.mp4"]:
                path.touch()
            output = parent / "output"
            argv = ["run_upper_body.sh", str(movie), str(sources[0]), "--output-dir", str(output)]
            with patch.object(sys, "argv", argv), patch.object(analyze_upper_body, "analyze_video") as run:
                run.side_effect = [ValueError("invalid video"), None]
                with self.assertRaises(SystemExit) as status:
                    analyze_upper_body.main()
                self.assertEqual(status.exception.code, 1)
            result = json.loads((output / "batch_summary.json").read_text())
            self.assertEqual([Path(row["source"]) for row in result], sources)
            self.assertEqual([row["status"] for row in result], ["failed", "ok"])
            self.assertEqual(result[0]["error"], "invalid video")
            self.assertNotEqual(result[0]["output_dir"], result[1]["output_dir"])


if __name__ == "__main__":
    unittest.main()
