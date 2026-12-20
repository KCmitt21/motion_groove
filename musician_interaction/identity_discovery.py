"""Discover an initial set of visible people and write reusable identity anchors.

Repeated counts reduce one-frame false detections. Optional instrument detection
uses nearby frames associated with the selected visible people.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .person_tracking import RoleTracker, detection_box
from .types import PoseDetection
from .video import FPS


@dataclass
class Candidate:
    frame_idx: int
    detections: list[PoseDetection]
    width: int
    height: int


def sample_indices(first: int, last: int, budget: int = 32) -> np.ndarray:
    """Sample early frames densely and the remainder of the interval sparsely."""
    if first > last or budget < 2:
        raise ValueError("Invalid discovery interval or sample budget")
    if budget == 2:
        return np.unique([first, last])
    early_end = min(last, first + int(min(8 * float(FPS), (last - first) * .4)))
    early = np.linspace(first, early_end, max(2, budget // 2), dtype=int)
    remaining = np.linspace(early_end, last, budget - len(early) + 1, dtype=int)
    return np.unique(np.r_[early, remaining])


def detection_quality(detection: PoseDetection) -> float:
    scores = detection.scores[:17]
    return float(np.nanmean(scores)) if len(scores) else 0.


def clean_detections(detections: list[PoseDetection], width: int, height: int) -> list[PoseDetection]:
    """Keep plausible body detections and suppress duplicate person boxes."""
    valid = []
    for detection in detections:
        points = detection.keypoints[:17]
        scores = detection.scores[:17]
        if np.sum((scores >= .3) & np.isfinite(points).all(axis=1)) < 3:
            continue
        box = detection_box(detection).copy()
        if not np.isfinite(box).all():
            continue
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        area = max(0., box[2] - box[0]) * max(0., box[3] - box[1])
        if area < .001 * width * height or detection_quality(detection) < .25:
            continue
        valid.append((detection, box, area))
    kept = []
    for detection, box, area in sorted(valid, key=lambda item: detection_quality(item[0]), reverse=True):
        duplicate = False
        for _, other, other_area in kept:
            overlap = np.maximum(0., np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])).prod()
            if overlap / max(area + other_area - overlap, 1.) > .65:
                duplicate = True
                break
        if not duplicate:
            kept.append((detection, box, area))
    return [item[0] for item in kept]


def select_candidate(candidates: list[Candidate], expected_count: int | None = None) -> tuple[Candidate, dict]:
    counts = Counter(len(candidate.detections) for candidate in candidates if candidate.detections)
    if not counts:
        raise ValueError("演奏者候補を検出できませんでした。明るく人物が映る解析区間を指定してください")
    if expected_count is None:
        repeated = [count for count, frequency in counts.items() if frequency >= 2]
        count = max(repeated) if repeated else max(counts, key=lambda value: (counts[value], -value))
    else:
        count = expected_count
    eligible = [candidate for candidate in candidates if len(candidate.detections) == count]
    if not eligible:
        raise ValueError(f"{count}人が同時に検出されたフレームがありません。人数・解析区間または手動JSONを確認してください")
    # Prefer early complete torso tracks; a hidden hip does not exclude a seated player.
    complete = [candidate for candidate in eligible if all(
        len(d.scores) > 12 and np.all(d.scores[[5, 6, 11, 12]] >= .3)
        and np.isfinite(d.keypoints[[5, 6, 11, 12]]).all() for d in candidate.detections)]
    selected = min(complete or eligible, key=lambda candidate: candidate.frame_idx)
    return selected, {"detected_count_frequencies": dict(sorted(counts.items())), "selected_count": count,
                      "count_source": "specified" if expected_count is not None else "repeated_visible_count",
                      "count_support_samples": counts[count],
                      "all_four_torso_points_valid": bool(complete)}


def make_identity_document(candidate: Candidate, roles: list[str] | None = None) -> dict:
    detections = sorted(candidate.detections, key=lambda d: float((detection_box(d)[0] + detection_box(d)[2]) / 2))
    named_roles = roles is not None
    roles = roles or [f"performer_{index + 1:02d}" for index in range(len(detections))]
    if len(roles) != len(detections) or len(set(roles)) != len(roles):
        raise ValueError("担当IDの数は検出人数と一致し、重複しない必要があります")
    regions = {}
    for role, detection in zip(roles, detections):
        x1, y1, x2, y2 = detection_box(detection).copy()
        x1, x2 = np.clip([x1, x2], 0, candidate.width)
        y1, y2 = np.clip([y1, y2], 0, candidate.height)
        regions[role] = [float(x1 / candidate.width), float(y1 / candidate.height),
                         float((x2 - x1) / candidate.width), float((y2 - y1) / candidate.height)]
    return {"version": 1, "performers": roles,
            "anchors": [{"time_sec": candidate.frame_idx / float(FPS), "frame_idx": candidate.frame_idx,
                         "regions": regions}],
            "coordinate_system": "normalized x,y,width,height; original video clock",
            "label_source": "user_supplied_left_to_right" if named_roles else "anonymous_person_ids"}


def read_frame(capture, frame_idx: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = capture.read()
    return frame if ok else None


def classify_anchor(capture, selected: Candidate, document: dict, estimator, instrument_detector,
                    first: int, last: int) -> tuple[dict, list[int]]:
    from .instrument_roles import frame_role_scores, summarize_roles

    anchor = document["anchors"][0]
    fps = float(FPS)
    frame = read_frame(capture, selected.frame_idx)
    if frame is None:
        raise ValueError("楽器推定用の初期フレームを読み出せません")
    span = round(6 * fps)
    left = max(first, min(selected.frame_idx - span // 2, last - span))
    indices = np.unique(np.linspace(left, min(last, left + span), 8, dtype=int))
    evidence = {role: [] for role in document["performers"]}
    sampled = [selected.frame_idx]

    def add_observation(people, image):
        for role, scores in frame_role_scores(people, instrument_detector.infer(image)).items():
            evidence[role].append(scores)

    def seed_tracker():
        tracker = RoleTracker(document["performers"], fps, {
            "anchors": [anchor], "max_gap_sec": 2., "motion_gate": .075, "appearance_gate": .55,
            "scene_cut_threshold": .18,
        })
        people = tracker.assign(selected.detections, frame, selected.frame_idx)
        return tracker, people

    tracker, people = seed_tracker()
    add_observation(people, frame)
    for direction, neighbors in ((1, indices[indices > selected.frame_idx]),
                                 (-1, indices[indices < selected.frame_idx][::-1])):
        if direction == -1:
            tracker, _ = seed_tracker()
        anchor_scene = tracker.scene_id
        for index in neighbors:
            image = read_frame(capture, index)
            if image is None:
                continue
            poses = clean_detections(estimator.infer(image), selected.width, selected.height)
            # Track backwards using increasing distances from the anchor for tracker timing.
            people = tracker.assign(poses, image, selected.frame_idx + direction * (int(index) - selected.frame_idx))
            if tracker.scene_id != anchor_scene:
                break
            if any(person is not None for person in people.values()):
                add_observation(people, image)
                sampled.append(int(index))

    names, metadata = summarize_roles(evidence)
    document = make_identity_document(selected, names)
    document["label_source"] = "automatic_instrument_roles"
    document["instrument_roles"] = metadata
    return document, sorted(sampled)


def discover_identities(video_path: Path, estimator, start_seconds: float, end_seconds: float,
                        roles: list[str] | None = None, expected_count: int | None = None,
                        sample_count: int = 32, preview_path: Path | None = None,
                        instrument_detector=None) -> dict:
    fps = float(FPS)
    first, last = int(np.ceil(start_seconds * fps)), int(np.ceil(end_seconds * fps)) - 1
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"自動初期指定用の動画を開けません: {video_path}")
    try:
        last = min(last, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)
        candidates = []
        for frame_idx in sample_indices(first, last, sample_count):
            frame = read_frame(capture, frame_idx)
            if frame is None:
                continue
            height, width = frame.shape[:2]
            detections = clean_detections(estimator.infer(frame), width, height)
            candidates.append(Candidate(int(frame_idx), detections, width, height))
        selected, diagnostics = select_candidate(candidates, len(roles) if roles else expected_count)
        document = make_identity_document(selected, roles)
        if instrument_detector is not None and roles is None:
            document, role_frames = classify_anchor(
                capture, selected, document, estimator, instrument_detector, first, last
            )
            diagnostics.update(instrument_role_frames=role_frames, instrument_model=instrument_detector.model_name)
        document["discovery"] = {**diagnostics, "sampled_frames": [c.frame_idx for c in candidates],
                                 "sampled_counts": [len(c.detections) for c in candidates],
                                 "scan_start_sec": start_seconds, "scan_end_sec": end_seconds,
                                 "limitation": "Counts describe visible people; audience members may be included. "
                                 "Off-screen players and identities across cuts are not guaranteed."}
        if preview_path:
            frame = read_frame(capture, selected.frame_idx)
            if frame is None:
                raise ValueError("初期指定の確認画像を読み出せません")
            for role, region in document["anchors"][0]["regions"].items():
                x, y, w, h = region
                p1 = (int(x * selected.width), int(y * selected.height))
                p2 = (int((x + w) * selected.width), int((y + h) * selected.height))
                cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
                label = role
                evidence = document.get("instrument_roles", {}).get(role)
                if evidence:
                    if evidence["primary"] != "unknown":
                        label = f'{role} {evidence["confidence"]:.2f}'
                        if len(evidence["roles"]) > 1:
                            label += " + vocal"
                    elif evidence["candidates"]:
                        guess, vote = max(evidence["candidates"].items(), key=lambda item: item[1]["score"])
                        label = f"{role}: unknown ({guess} {vote['score']:.2f})"
                    else:
                        label = f"{role}: unknown"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (text_width, text_height), baseline = cv2.getTextSize(label, font, .65, 2)
                text_x = max(0, min(p1[0], selected.width - text_width - 2))
                text_y = max(text_height + 2, min(p1[1], selected.height - baseline))
                cv2.rectangle(frame, (text_x, text_y - text_height - 2),
                              (text_x + text_width + 2, text_y + baseline), (0, 0, 0), -1)
                cv2.putText(frame, label, (text_x, text_y), font, .65, (0, 255, 255), 2)
            if not cv2.imwrite(str(preview_path), frame):
                raise ValueError(f"初期指定の確認画像を保存できません: {preview_path}")
        return document
    finally:
        capture.release()
