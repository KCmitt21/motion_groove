from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy import optimize


@dataclass
class PosthocCalibrationResult:
    calibration: dict[str, Any]
    matches: pd.DataFrame
    pairs: pd.DataFrame


def _camera_matrix(width: int, height: int, focal_px: float) -> np.ndarray:
    return np.array([
        [focal_px, 0.0, width / 2.0],
        [0.0, focal_px, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=float)


def _essential_singular_mismatch(fundamental: np.ndarray, first: np.ndarray,
                                 second: np.ndarray) -> float:
    singular = np.linalg.svd(second.T @ fundamental @ first, compute_uv=False)
    denominator = max(float(singular[0] + singular[1]), 1e-12)
    return float((singular[0] - singular[1]) / denominator)


def estimate_shared_focal_length(
    fundamentals: dict[tuple[str, str], np.ndarray],
    image_sizes: dict[str, tuple[int, int]],
    config: dict,
) -> tuple[float, dict[str, np.ndarray], float]:
    """Estimate one focal length under the same-camera-mode assumption.

    A fundamental matrix becomes an essential matrix only when its first two
    singular values agree.  The weak field-of-view prior prevents numerically
    valid but physically implausible self-calibration solutions.
    """
    explicit = config.get("shared_focal_length_px")
    maximum_width = max(width for width, _ in image_sizes.values())
    prior_fov = float(config.get("horizontal_fov_prior_deg", 90.0))
    prior = maximum_width / (2.0 * np.tan(np.radians(prior_fov) / 2.0))
    prior_weight = float(config.get("focal_prior_weight", 1e-4))

    def matrices(focal: float) -> dict[str, np.ndarray]:
        return {
            camera: _camera_matrix(width, height, focal)
            for camera, (width, height) in image_sizes.items()
        }

    def objective(log_focal: float) -> float:
        focal = float(np.exp(log_focal))
        intrinsics = matrices(focal)
        mismatch = [
            _essential_singular_mismatch(matrix, intrinsics[first], intrinsics[second])
            for (first, second), matrix in fundamentals.items()
        ]
        return float(np.mean(np.square(mismatch)) + prior_weight * np.log(focal / prior) ** 2)

    if explicit is None or str(explicit).lower() == "auto":
        low_ratio, high_ratio = config.get("focal_length_bounds_width_ratio", [.3, 2.0])
        result = optimize.minimize_scalar(
            objective,
            bounds=(np.log(float(low_ratio) * maximum_width),
                    np.log(float(high_ratio) * maximum_width)),
            method="bounded",
            options={"xatol": 1e-8},
        )
        if not result.success:
            raise RuntimeError(f"Post-hoc focal-length optimization failed: {result.message}")
        focal = float(np.exp(result.x))
    else:
        focal = float(explicit)
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError(f"Invalid post-hoc focal length: {focal}")
    intrinsics = matrices(focal)
    mismatch = float(np.sqrt(np.mean([
        _essential_singular_mismatch(matrix, intrinsics[first], intrinsics[second]) ** 2
        for (first, second), matrix in fundamentals.items()
    ])))
    return focal, intrinsics, mismatch


def _person_exclusion_mask(keypoints: pd.DataFrame, camera: str, frame_idx: int,
                           width: int, height: int, scale: float,
                           score_threshold: float, margin_fraction: float) -> np.ndarray:
    mask = np.full((int(round(height * scale)), int(round(width * scale))), 255, np.uint8)
    selected = keypoints[
        keypoints["camera"].eq(camera)
        & keypoints["frame_idx"].eq(frame_idx)
        & keypoints["score"].ge(score_threshold)
        & np.isfinite(keypoints["x"])
        & np.isfinite(keypoints["y"])
    ]
    for _, performer in selected.groupby("performer"):
        x0, x1 = performer["x"].min(), performer["x"].max()
        y0, y1 = performer["y"].min(), performer["y"].max()
        span = max(float(x1 - x0), float(y1 - y0), 1.0)
        margin = max(20.0, span * margin_fraction)
        left = int(np.floor(max(0.0, x0 - margin) * scale))
        right = int(np.ceil(min(width - 1.0, x1 + margin) * scale))
        top = int(np.floor(max(0.0, y0 - margin) * scale))
        bottom = int(np.ceil(min(height - 1.0, y1 + margin) * scale))
        cv2.rectangle(mask, (left, top), (right, bottom), 0, thickness=-1)
    return mask


def _ratio_matches(first_descriptors: np.ndarray | None,
                   second_descriptors: np.ndarray | None,
                   ratio: float, mutual: bool) -> list[cv2.DMatch]:
    if first_descriptors is None or second_descriptors is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(first_descriptors, second_descriptors, k=2)
    selected = [item[0] for item in forward if len(item) == 2 and item[0].distance < ratio * item[1].distance]
    if not mutual:
        return selected
    reverse = matcher.knnMatch(second_descriptors, first_descriptors, k=2)
    reverse_pairs = {
        item[0].queryIdx: item[0].trainIdx
        for item in reverse if len(item) == 2 and item[0].distance < ratio * item[1].distance
    }
    return [match for match in selected if reverse_pairs.get(match.trainIdx) == match.queryIdx]


def _sampson_errors(first: np.ndarray, second: np.ndarray,
                    fundamental: np.ndarray) -> np.ndarray:
    first_h = np.column_stack([first, np.ones(len(first))])
    second_h = np.column_stack([second, np.ones(len(second))])
    f_first = (fundamental @ first_h.T).T
    ft_second = (fundamental.T @ second_h.T).T
    numerator = np.sum(second_h * f_first, axis=1) ** 2
    denominator = (
        f_first[:, 0] ** 2 + f_first[:, 1] ** 2
        + ft_second[:, 0] ** 2 + ft_second[:, 1] ** 2
    )
    return numerator / np.maximum(denominator, 1e-12)


def _enforce_essential(matrix: np.ndarray) -> np.ndarray:
    left, singular, right = np.linalg.svd(matrix)
    if np.linalg.det(left @ right) < 0:
        right[-1] *= -1
    mean = float((singular[0] + singular[1]) / 2.0)
    return left @ np.diag([mean, mean, 0.0]) @ right


def _recover_pose(fundamental: np.ndarray, first_points: np.ndarray,
                  second_points: np.ndarray, first_intrinsic: np.ndarray,
                  second_intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    essential = _enforce_essential(second_intrinsic.T @ fundamental @ first_intrinsic)
    first_normalized = cv2.undistortPoints(
        first_points.reshape(-1, 1, 2), first_intrinsic, None
    ).reshape(-1, 2)
    second_normalized = cv2.undistortPoints(
        second_points.reshape(-1, 1, 2), second_intrinsic, None
    ).reshape(-1, 2)
    count, rotation, translation, _ = cv2.recoverPose(
        essential, first_normalized, second_normalized, np.eye(3)
    )
    return rotation, translation.reshape(3), int(count)


def _translation_scales(reference: str, close_cameras: list[str],
                        poses: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]) \
                        -> tuple[dict[str, float], float, str]:
    scales = {reference: 1.0, **{camera: 1.0 for camera in close_cameras}}
    if len(close_cameras) != 2:
        return scales, np.nan, "unit baselines: exactly two close cameras were not configured"
    first, second = close_cameras
    auxiliary_key = (first, second)
    if auxiliary_key not in poses:
        return scales, np.nan, "unit baselines: close-close background pose unavailable"
    r_first, t_first = poses[(reference, first)]
    r_second, t_second = poses[(reference, second)]
    r_pair, t_pair = poses[auxiliary_key]
    first_center_direction = -r_first.T @ t_first
    second_center_direction = -r_second.T @ t_second
    pair_direction_in_reference = -r_first.T @ r_pair.T @ t_pair
    system = np.column_stack([
        second_center_direction, -first_center_direction, -pair_direction_in_reference,
    ])
    _, _, right = np.linalg.svd(system)
    solution = right[-1]
    if np.sum(solution[:2]) < 0:
        solution *= -1
    if np.any(solution <= 0) or not np.isfinite(solution).all():
        return scales, float(np.linalg.norm(system @ solution)), (
            "unit baselines: three-camera translation-scale solution was not physically positive"
        )
    solution /= float(np.mean(solution[:2]))
    scales[first] = float(solution[1])
    scales[second] = float(solution[0])
    residual = float(np.linalg.norm(system @ solution))
    return scales, residual, "three-camera cycle scale; one arbitrary global scale remains"


def _triplet_translation_scales(
    reference: str,
    close_cameras: list[str],
    poses: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    intrinsics: dict[str, np.ndarray],
    matches: pd.DataFrame,
    minimum_triplets: int,
) -> tuple[dict[str, float] | None, int, float]:
    """Align pairwise baseline scales with background points seen by all cameras."""
    if len(close_cameras) != 2 or "feature_a_idx" not in matches:
        return None, 0, np.nan
    first, second = close_cameras
    first_matches = matches[
        matches["camera_a"].eq(reference)
        & matches["camera_b"].eq(first)
        & matches["fundamental_inlier"].astype(bool)
    ]
    second_matches = matches[
        matches["camera_a"].eq(reference)
        & matches["camera_b"].eq(second)
        & matches["fundamental_inlier"].astype(bool)
    ]
    common = first_matches.merge(
        second_matches,
        on=["frame_idx", "feature_a_idx"],
        suffixes=("_first", "_second"),
    )
    if common.empty:
        return None, 0, np.nan
    r_first, t_first = poses[(reference, first)]
    r_second, t_second = poses[(reference, second)]
    p_reference = intrinsics[reference] @ np.hstack([np.eye(3), np.zeros((3, 1))])
    p_first = intrinsics[first] @ np.hstack([r_first, t_first.reshape(3, 1)])
    p_second = intrinsics[second] @ np.hstack([r_second, t_second.reshape(3, 1)])
    ratios = []
    for row in common.itertuples():
        wide = np.array([[row.x_a_first], [row.y_a_first]], dtype=float)
        first_xy = np.array([[row.x_b_first], [row.y_b_first]], dtype=float)
        second_xy = np.array([[row.x_b_second], [row.y_b_second]], dtype=float)
        first_h = cv2.triangulatePoints(p_reference, p_first, wide, first_xy)[:, 0]
        second_h = cv2.triangulatePoints(p_reference, p_second, wide, second_xy)[:, 0]
        if abs(first_h[3]) < 1e-12 or abs(second_h[3]) < 1e-12:
            continue
        first_point = first_h[:3] / first_h[3]
        second_point = second_h[:3] / second_h[3]
        if first_point[2] <= 0 or second_point[2] <= 0:
            continue
        ratio = float(first_point[2] / second_point[2])
        if np.isfinite(ratio) and .05 <= ratio <= 20.0:
            ratios.append(ratio)
    if len(ratios) < minimum_triplets:
        return None, len(ratios), np.nan
    values = np.asarray(ratios)
    median = float(np.median(values))
    mad_fraction = float(np.median(np.abs(values - median)) / max(abs(median), 1e-12))
    scales = {reference: 1.0, first: 1.0, second: median}
    return scales, len(values), mad_fraction


def estimate_posthoc_calibration(
    camera_paths: dict[str, Path],
    keypoints: pd.DataFrame,
    fps: float,
    config: dict,
    output_path: Path | None = None,
) -> PosthocCalibrationResult:
    reference = str(config.get("reference_camera", "cam_wide"))
    performer_cameras = dict(config.get("performer_cameras", {
        "guitarist": "cam_guitar_close", "bassist": "cam_bass_close",
    }))
    close_cameras = list(dict.fromkeys(performer_cameras.values()))
    cameras = [reference, *close_cameras]
    missing = [camera for camera in cameras if camera not in camera_paths]
    if missing:
        raise ValueError(f"Post-hoc calibration video cameras are missing: {missing}")

    captures: dict[str, cv2.VideoCapture] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    for camera in cameras:
        capture = cv2.VideoCapture(str(camera_paths[camera]))
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open post-hoc calibration video: {camera_paths[camera]}")
        captures[camera] = capture
        image_sizes[camera] = (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    minimum_time = float(keypoints["time_sec"].min())
    maximum_time = float(keypoints["time_sec"].max())
    configured_times = config.get("sample_times_sec")
    if configured_times:
        sample_times = [float(value) for value in configured_times]
    else:
        start = max(minimum_time, float(config.get("sample_start_sec", minimum_time)))
        end = min(maximum_time, float(config.get("sample_end_sec", maximum_time)))
        count = int(config.get("sample_count", 12))
        if end <= start or count < 2:
            raise ValueError("Post-hoc calibration needs at least two sample times")
        sample_times = np.linspace(start, end, count).tolist()

    resize = float(config.get("feature_scale", .5))
    ratio = float(config.get("match_ratio", .72))
    mutual = bool(config.get("mutual_matching", True))
    maximum_features = int(config.get("maximum_features", 12000))
    score_threshold = float(config.get("keypoint_score_threshold", .3))
    margin_fraction = float(config.get("person_mask_margin_fraction", .2))
    detector = cv2.SIFT_create(nfeatures=maximum_features)
    camera_pairs = [(reference, camera) for camera in close_cameras]
    if len(close_cameras) == 2:
        camera_pairs.append((close_cameras[0], close_cameras[1]))
    match_rows: list[dict[str, Any]] = []
    try:
        for sample_time in sample_times:
            frame_idx = int(round(sample_time * fps))
            features: dict[str, tuple[list[cv2.KeyPoint], np.ndarray | None]] = {}
            for camera in cameras:
                captures[camera].set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = captures[camera].read()
                if not ok:
                    continue
                width, height = image_sizes[camera]
                mask = _person_exclusion_mask(
                    keypoints, camera, frame_idx, width, height, resize,
                    score_threshold, margin_fraction,
                )
                scaled = cv2.resize(frame, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
                features[camera] = detector.detectAndCompute(gray, mask)
            for first, second in camera_pairs:
                if first not in features or second not in features:
                    continue
                first_keypoints, first_descriptors = features[first]
                second_keypoints, second_descriptors = features[second]
                matches = _ratio_matches(
                    first_descriptors, second_descriptors, ratio, mutual
                )
                for match in matches:
                    first_xy = np.asarray(first_keypoints[match.queryIdx].pt) / resize
                    second_xy = np.asarray(second_keypoints[match.trainIdx].pt) / resize
                    match_rows.append({
                        "camera_a": first, "camera_b": second,
                        "frame_idx": frame_idx, "time_sec": frame_idx / fps,
                        "x_a": first_xy[0], "y_a": first_xy[1],
                        "x_b": second_xy[0], "y_b": second_xy[1],
                        "descriptor_distance": float(match.distance),
                        "feature_a_idx": int(match.queryIdx),
                        "feature_b_idx": int(match.trainIdx),
                    })
    finally:
        for capture in captures.values():
            capture.release()
    matches = pd.DataFrame(match_rows)
    if matches.empty:
        raise ValueError("No static-background feature matches were found")

    fundamentals: dict[tuple[str, str], np.ndarray] = {}
    inlier_points: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    pair_rows: list[dict[str, Any]] = []
    matches["fundamental_inlier"] = False
    matches["sampson_error_px2"] = np.nan
    threshold = float(config.get("fundamental_ransac_threshold_px", 1.5))
    confidence = float(config.get("fundamental_confidence", .999))
    minimum_inliers = int(config.get("minimum_fundamental_inliers", 25))
    minimum_auxiliary_inliers = int(config.get("minimum_auxiliary_inliers", 10))
    required = {(reference, camera) for camera in close_cameras}
    for pair, pair_data in matches.groupby(["camera_a", "camera_b"], sort=False):
        # Repeated samples often rediscover the exact same static corner.  Keep one
        # representative so a single textured object cannot dominate RANSAC.
        quantized = np.rint(pair_data[["x_a", "y_a", "x_b", "y_b"]].to_numpy() / 2.0)
        _, unique_indices = np.unique(quantized, axis=0, return_index=True)
        unique = pair_data.iloc[np.sort(unique_indices)]
        first = unique[["x_a", "y_a"]].to_numpy(dtype=np.float32)
        second = unique[["x_b", "y_b"]].to_numpy(dtype=np.float32)
        if len(unique) < 8:
            continue
        fundamental, inlier_mask = cv2.findFundamentalMat(
            first, second, cv2.USAC_MAGSAC, threshold, confidence, 100000
        )
        if fundamental is None or fundamental.shape != (3, 3) or inlier_mask is None:
            continue
        inlier = inlier_mask.ravel().astype(bool)
        required_for_pair = minimum_inliers if pair in required else minimum_auxiliary_inliers
        if int(inlier.sum()) < required_for_pair:
            continue
        fundamental /= max(float(np.linalg.norm(fundamental)), 1e-12)
        fundamentals[pair] = fundamental
        inlier_points[pair] = (first[inlier], second[inlier])
        all_first = pair_data[["x_a", "y_a"]].to_numpy(dtype=float)
        all_second = pair_data[["x_b", "y_b"]].to_numpy(dtype=float)
        errors = _sampson_errors(all_first, all_second, fundamental)
        pair_inlier = errors <= threshold ** 2
        matches.loc[pair_data.index, "fundamental_inlier"] = pair_inlier
        matches.loc[pair_data.index, "sampson_error_px2"] = errors
        pair_rows.append({
            "camera_a": pair[0], "camera_b": pair[1],
            "raw_matches": len(pair_data), "unique_matches": len(unique),
            "fundamental_inliers": int(inlier.sum()),
            "median_inlier_sampson_error_px": float(np.sqrt(np.median(
                _sampson_errors(first[inlier], second[inlier], fundamental)
            ))),
        })
    missing_pairs = sorted(required - set(fundamentals))
    if missing_pairs:
        raise ValueError(
            f"Insufficient static-background inliers for required camera pairs: {missing_pairs}"
        )

    # A weak close-close overlap may still help recover relative baseline scale,
    # but must not influence focal self-calibration.  The two well-observed
    # wide-close pairs determine the shared focal length.
    focal, intrinsics, essential_mismatch = estimate_shared_focal_length(
        {pair: fundamentals[pair] for pair in required}, image_sizes, config
    )
    maximum_mismatch = float(config.get("maximum_essential_singular_mismatch", .02))
    if essential_mismatch > maximum_mismatch:
        raise ValueError(
            "Post-hoc intrinsic self-calibration is unstable: essential singular-value "
            f"mismatch {essential_mismatch:.4f} exceeds {maximum_mismatch:.4f}"
        )
    poses: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    pose_counts: dict[tuple[str, str], int] = {}
    for pair, fundamental in fundamentals.items():
        first, second = inlier_points[pair]
        rotation, translation, count = _recover_pose(
            fundamental, first, second, intrinsics[pair[0]], intrinsics[pair[1]]
        )
        poses[pair] = (rotation, translation)
        pose_counts[pair] = count

    scales, triplet_count, triplet_scale_mad = _triplet_translation_scales(
        reference, close_cameras, poses, intrinsics, matches,
        int(config.get("minimum_three_view_triplets", 5)),
    )
    if scales is not None and triplet_scale_mad > float(
        config.get("maximum_three_view_scale_mad_fraction", .1)
    ):
        scales = None
    if scales is not None:
        scale_cycle_residual = np.nan
        scale_note = "three-view background-point scale; one arbitrary global scale remains"
    else:
        scales, scale_cycle_residual, scale_note = _translation_scales(
            reference, close_cameras, poses
        )
    if bool(config.get("require_common_scale", True)) and scale_note.startswith("unit baselines"):
        raise ValueError(
            "Post-hoc calibration could not align both close-camera baselines to one common "
            f"scene scale ({scale_note})"
        )
    pair_table = pd.DataFrame(pair_rows)
    if not pair_table.empty:
        pair_table["recover_pose_points"] = [
            pose_counts.get((row.camera_a, row.camera_b), 0)
            for row in pair_table.itertuples()
        ]
    cameras_payload: dict[str, Any] = {}
    identity = np.eye(3)
    zeros = np.zeros(3)
    for camera in cameras:
        if camera == reference:
            rotation, translation = identity, zeros
        else:
            rotation, unit_translation = poses[(reference, camera)]
            translation = unit_translation * scales[camera]
        width, height = image_sizes[camera]
        cameras_payload[camera] = {
            "image_size": [width, height],
            "camera_matrix": intrinsics[camera].tolist(),
            "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            "rotation": rotation.tolist(),
            "translation": np.asarray(translation).reshape(3, 1).tolist(),
            "focal_length_source": (
                "shared_self_calibration" if config.get("shared_focal_length_px") in (None, "auto")
                else "configured"
            ),
            "baseline_scale": scales[camera],
        }
    calibration = {
        "method": "posthoc_static_background_self_calibration",
        "reference_camera": reference,
        "coordinate_unit": "arbitrary_scene_scale",
        "performer_cameras": performer_cameras,
        "shared_focal_length_px": focal,
        "horizontal_fov_deg": float(2 * np.degrees(np.arctan(
            image_sizes[reference][0] / (2 * focal)
        ))),
        "essential_singular_mismatch_rms": essential_mismatch,
        "translation_scale_cycle_residual": scale_cycle_residual,
        "translation_scale_method": scale_note,
        "three_view_scale_triplets": triplet_count,
        "three_view_scale_mad_fraction": triplet_scale_mad,
        "sample_times_sec": sample_times,
        "assumptions": [
            "all cameras used the same rectilinear focal setting",
            "principal points are image centers and lens distortion is negligible",
            "matched background points are static",
            "one arbitrary global scale remains without a measured scene distance",
        ],
        "cameras": cameras_payload,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    return PosthocCalibrationResult(calibration, matches, pair_table)
