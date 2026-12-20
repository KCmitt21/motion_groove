"""Conservative role tracking with motion, torso appearance and explicit identity anchors."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import PoseDetection


def detection_box(detection: PoseDetection) -> np.ndarray:
    if detection.bbox is not None and len(detection.bbox) >= 4:
        return np.asarray(detection.bbox[:4], dtype=float)
    valid = (detection.scores >= .3) & np.isfinite(detection.keypoints).all(axis=1)
    points = detection.keypoints[valid]
    return np.r_[points.min(axis=0), points.max(axis=0)]


def torso_descriptor(frame: np.ndarray, detection: PoseDetection) -> np.ndarray:
    indices = [i for i in (5, 6, 11, 12) if i < len(detection.scores)
               and detection.scores[i] >= .3 and np.isfinite(detection.keypoints[i]).all()]
    if len(indices) >= 3:
        points = detection.keypoints[indices]
        x1, y1 = points.min(axis=0)
        x2, y2 = points.max(axis=0)
    else:
        x1, y1, x2, y2 = detection_box(detection)
        y1, y2 = y1 + .2 * (y2 - y1), y1 + .65 * (y2 - y1)
    height, width = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width, int(x2) + 1), min(height, int(y2) + 1)
    if x2 <= x1 or y2 <= y1:
        return np.zeros(96, dtype=float)
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    # Include brightness to distinguish white clothing from black clothing.
    histogram = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 4], [0, 180, 0, 256, 0, 256])
    histogram = histogram.ravel().astype(float)
    return histogram / max(float(histogram.sum()), 1.0)


def appearance_distance(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.sqrt(max(0., 1. - np.sqrt(first * second).sum())))


@dataclass
class RoleTrack:
    center: np.ndarray
    velocity: np.ndarray
    appearance: np.ndarray
    last_frame: int
    epoch: int = 0


class RoleTracker:
    """Track arbitrary roles; a rejected/ambiguous match remains missing.

    Anchors use normalized x,y,width,height and absolute frame indices. A role
    is supplied by the user; this tracker does not recognize musical instruments.
    """

    def __init__(self, roles: list[str], fps: float, config: dict | None = None):
        self.roles = roles
        self.fps = fps
        self.config = config or {}
        self.min_score = float(self.config.get("score_threshold", .3))
        self.max_gap = int(round(float(self.config.get("max_gap_sec", 1.)) * fps))
        self.motion_gate = float(self.config.get("motion_gate", .18))
        self.appearance_gate = float(self.config.get("appearance_gate", .6))
        self.margin = float(self.config.get("ambiguity_margin", .035))
        self.initial_order = self.config.get("initial_left_to_right", roles)
        if not roles or len(set(roles)) != len(roles) or sorted(self.initial_order) != sorted(roles):
            raise ValueError("role IDs must be distinct and initial_left_to_right must list every role exactly once")
        self.anchors = sorted(self.config.get("anchors", []), key=lambda item: item["frame_idx"])
        self.anchor_index = 0
        self.pending: dict[str, tuple[list[float], int]] = {}
        self.tracks: dict[str, RoleTrack] = {}
        self.scene_id = 0
        self.previous_image: np.ndarray | None = None
        self.last_rows: list[dict] = []
        self.ever_initialized = False

    def assign(self, detections: list[PoseDetection], frame: np.ndarray,
               frame_idx: int) -> dict[str, PoseDetection | None]:
        output = dict.fromkeys(self.roles)
        height, width = frame.shape[:2]
        diagonal = float(np.hypot(width, height))
        image = cv2.resize(frame, (64, 36)).astype(float) / 255.
        cut = self.previous_image is not None and float(np.abs(image - self.previous_image).mean()) > float(
            self.config.get("scene_cut_threshold", .3))
        self.previous_image = image
        if cut:
            self.scene_id += 1
            # Keep reference appearances but require reacquisition after a cut.
            for track in self.tracks.values():
                track.last_frame = frame_idx - self.max_gap - 1
                track.velocity[:] = 0
        while self.anchor_index < len(self.anchors) and self.anchors[self.anchor_index]["frame_idx"] <= frame_idx:
            anchor = self.anchors[self.anchor_index]
            self.scene_id += 1  # prevent lagged comparisons across manual identity corrections
            for role, region in anchor["regions"].items():
                self.pending[role] = (region, frame_idx + max(1, int(self.fps)))
            self.anchor_index += 1
        self.pending = {role: value for role, value in self.pending.items() if value[1] >= frame_idx}
        usable = [d for d in detections if np.sum(
            (d.scores[:17] >= self.min_score) & np.isfinite(d.keypoints[:17]).all(axis=1)) >= 3]
        centers = [((box := detection_box(d))[:2] + box[2:]) / 2 for d in usable]
        descriptors = [torso_descriptor(frame, d) for d in usable]
        costs = np.full((len(self.roles), len(usable)), 1e6)
        modes = {}
        # Left-to-right initialization is atomic: never label a partial detection set.
        initial_indices = None
        if not self.ever_initialized and not self.anchors and len(usable) == len(self.roles):
            initial_indices = dict(zip(self.initial_order, np.argsort([c[0] for c in centers])))
        for row, role in enumerate(self.roles):
            if role in self.pending:
                modes[role] = "anchor"
                x, y, w, h = self.pending[role][0]
                anchor_center = np.array([x + w / 2, y + h / 2]) * [width, height]
                for column, center in enumerate(centers):
                    # Center containment avoids selecting an overlapping person's whole bbox.
                    if x <= center[0] / width <= x + w and y <= center[1] / height <= y + h:
                        costs[row, column] = np.linalg.norm(center - anchor_center) / diagonal
            elif initial_indices is not None:
                modes[role] = "initial_order"
                costs[row, initial_indices[role]] = 0.
            elif role in self.tracks:
                track = self.tracks[role]
                gap = frame_idx - track.last_frame
                stale = gap > self.max_gap
                modes[role] = "reidentified" if stale else "tracked"
                prediction = track.center + track.velocity * min(gap, 5)
                for column, center in enumerate(centers):
                    distance = float(np.linalg.norm(center - prediction) / diagonal)
                    appearance = appearance_distance(track.appearance, descriptors[column])
                    if stale:
                        if appearance <= min(.35, self.appearance_gate):
                            costs[row, column] = appearance
                    elif distance <= self.motion_gate and appearance <= self.appearance_gate:
                        costs[row, column] = distance + .3 * appearance
        matched = {}
        if usable:
            rows, columns = linear_sum_assignment(costs)
            for row, column in zip(rows, columns):
                role = self.roles[row]
                cost = costs[row, column]
                if cost >= 1e5:
                    continue
                if modes[role] not in {"anchor", "initial_order"}:
                    alternatives = np.r_[np.delete(costs[row], column), np.delete(costs[:, column], row)]
                    if len(alternatives) and alternatives.min() - cost < self.margin:
                        continue
                old = self.tracks.get(role)
                discontinuity = old is None or frame_idx != old.last_frame + 1 or modes[role] == "anchor"
                epoch = (old.epoch + int(discontinuity)) if old else 0
                velocity = np.zeros(2) if discontinuity else .5 * old.velocity + .5 * (centers[column] - old.center)
                appearance = descriptors[column] if old is None or modes[role] == "anchor" else (
                    .95 * old.appearance + .05 * descriptors[column])
                self.tracks[role] = RoleTrack(centers[column], velocity, appearance, frame_idx, epoch)
                output[role] = usable[column]
                matched[role] = (column, float(cost), epoch)
                self.pending.pop(role, None)
                self.ever_initialized = True
        self.last_rows = []
        for role in self.roles:
            column, cost, epoch = matched.get(role, (None, np.nan, self.tracks[role].epoch if role in self.tracks else -1))
            box = detection_box(usable[column]) if column is not None else np.full(4, np.nan)
            self.last_rows.append({
                "frame_idx": frame_idx, "time_sec": frame_idx / self.fps, "performer": role,
                "scene_id": self.scene_id, "identity_epoch": epoch,
                "status": modes.get(role, "uninitialized") if column is not None else "missing",
                "assignment_cost": cost, "bbox_x1": box[0], "bbox_y1": box[1],
                "bbox_x2": box[2], "bbox_y2": box[3], "scene_cut": cut,
            })
        return output
