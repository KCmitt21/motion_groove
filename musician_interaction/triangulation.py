from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def load_calibration(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_projection_matrices(path: Path) -> dict[str, np.ndarray]:
    data = load_calibration(path)
    projections = {}
    for camera, params in data["cameras"].items():
        intrinsic = np.asarray(params["camera_matrix"], float)
        rotation = np.asarray(params["rotation"], float)
        translation = np.asarray(params["translation"], float).reshape(3, 1)
        projections[camera] = intrinsic @ np.hstack([rotation, translation])
    return projections


def triangulate_dlt(observations: dict[str, np.ndarray], projections: dict[str, np.ndarray]) -> np.ndarray:
    rows = []
    for camera, point in observations.items():
        projection = projections[camera]
        rows.extend([point[0] * projection[2] - projection[0], point[1] * projection[2] - projection[1]])
    _, _, vh = np.linalg.svd(np.asarray(rows))
    homogeneous = vh[-1]
    return homogeneous[:3] / homogeneous[3] if abs(homogeneous[3]) > 1e-12 else np.full(3, np.nan)


def reprojection_error(point: np.ndarray, observation: np.ndarray, projection: np.ndarray) -> float:
    homogeneous = np.r_[point, 1.0]
    projected = projection @ homogeneous
    projected = projected[:2] / projected[2]
    return float(np.linalg.norm(projected - observation))


def _undistort_pixel(observation: np.ndarray, params: dict) -> np.ndarray:
    intrinsic = np.asarray(params["camera_matrix"], dtype=float)
    distortion = np.asarray(params.get("distortion", []), dtype=float)
    if not distortion.size or np.allclose(distortion, 0):
        return observation.astype(float)
    return cv2.undistortPoints(
        observation.reshape(1, 1, 2).astype(float), intrinsic, distortion, P=intrinsic
    ).reshape(2)


def _calibrated_reprojection_error(point: np.ndarray, observation: np.ndarray,
                                    params: dict) -> float:
    intrinsic = np.asarray(params["camera_matrix"], dtype=float)
    distortion = np.asarray(params.get("distortion", []), dtype=float)
    rotation = np.asarray(params["rotation"], dtype=float)
    translation = np.asarray(params["translation"], dtype=float).reshape(3, 1)
    rotation_vector, _ = cv2.Rodrigues(rotation)
    projected, _ = cv2.projectPoints(
        point.reshape(1, 1, 3), rotation_vector, translation, intrinsic, distortion
    )
    return float(np.linalg.norm(projected.reshape(2) - observation))


def _minimum_triangulation_angle(point: np.ndarray, observations: dict[str, np.ndarray],
                                 camera_params: dict[str, dict]) -> float:
    rays = []
    for camera in observations:
        params = camera_params[camera]
        rotation = np.asarray(params["rotation"], dtype=float)
        translation = np.asarray(params["translation"], dtype=float).reshape(3)
        center = -rotation.T @ translation
        ray = point - center
        norm = np.linalg.norm(ray)
        if norm > 1e-12:
            rays.append(ray / norm)
    angles = []
    for first in range(len(rays)):
        for second in range(first + 1, len(rays)):
            cosine = np.clip(float(np.dot(rays[first], rays[second])), -1.0, 1.0)
            angles.append(float(np.degrees(np.arccos(cosine))))
    return min(angles) if angles else np.nan


def triangulate_table(keypoints: pd.DataFrame, calibration_path: Path,
                      min_score: float = 0.5,
                      quality_config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    calibration = load_calibration(calibration_path)
    camera_params = calibration["cameras"]
    projections = load_projection_matrices(calibration_path)
    quality_config = quality_config or {}
    minimum_angle = float(quality_config.get("minimum_triangulation_angle_deg", 0.0))
    maximum_error = float(quality_config.get("maximum_reprojection_error_px", np.inf))
    require_positive_depth = bool(quality_config.get("require_positive_depth", True))
    points_rows, error_rows = [], []
    group_columns = ["frame_idx", "time_sec", "performer", "keypoint"]
    for keys, data in keypoints.groupby(group_columns, dropna=False):
        raw_observations = {
            row.camera: np.array([row.x, row.y], float) for row in data.itertuples()
            if row.camera in projections and row.score >= min_score and np.isfinite([row.x, row.y]).all()
        }
        if len(raw_observations) < 2:
            continue
        observations = {
            camera: _undistort_pixel(observation, camera_params[camera])
            for camera, observation in raw_observations.items()
        }
        point = triangulate_dlt(observations, projections)
        errors = {
            camera: _calibrated_reprojection_error(point, observation, camera_params[camera])
            for camera, observation in raw_observations.items()
        }
        positive_depth = all(
            float((np.asarray(camera_params[camera]["rotation"], dtype=float) @ point
                   + np.asarray(camera_params[camera]["translation"], dtype=float).reshape(3))[2]) > 0
            for camera in observations
        )
        angle = _minimum_triangulation_angle(point, observations, camera_params)
        maximum_observed_error = max(errors.values(), default=np.inf)
        rejection_reasons = []
        if not np.isfinite(point).all():
            rejection_reasons.append("nonfinite_point")
        if require_positive_depth and not positive_depth:
            rejection_reasons.append("negative_depth")
        if not np.isfinite(angle) or angle < minimum_angle:
            rejection_reasons.append("small_triangulation_angle")
        if maximum_observed_error > maximum_error:
            rejection_reasons.append("large_reprojection_error")
        accepted = not rejection_reasons
        common = dict(zip(group_columns, keys))
        if accepted:
            points_rows.append(common | {
                "x_m": point[0], "y_m": point[1], "z_m": point[2],
                "n_views": len(observations), "triangulation_angle_deg": angle,
                "maximum_reprojection_error_px": maximum_observed_error,
                "coordinate_unit": calibration.get("coordinate_unit", "meter"),
                "calibration_method": calibration.get("method", "charuco"),
            })
        for camera, error in errors.items():
            error_rows.append(common | {
                "camera": camera, "reprojection_error_px": error,
                "triangulation_angle_deg": angle, "positive_depth_all_views": positive_depth,
                "accepted": accepted,
                "rejection_reason": ";".join(rejection_reasons) if rejection_reasons else None,
                "calibration_method": calibration.get("method", "charuco"),
            })
    return pd.DataFrame(points_rows), pd.DataFrame(error_rows)
