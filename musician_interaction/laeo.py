from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .types import HeadPose


def angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    """Return the unsigned angle between two 3D vectors in degrees."""
    first = np.asarray(first, dtype=float).reshape(-1)
    second = np.asarray(second, dtype=float).reshape(-1)
    if first.size != 3 or second.size != 3 or not np.isfinite(first).all() or not np.isfinite(second).all():
        return np.nan
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= np.finfo(float).eps:
        return np.nan
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def laeo_metrics(
    head_a: HeadPose | None,
    head_b: HeadPose | None,
    sigma_deg: float,
) -> dict[str, float]:
    """Compute continuous looking-at-each-other evidence for one frame."""
    sigma_deg = float(sigma_deg)
    if not np.isfinite(sigma_deg) or sigma_deg <= 0:
        raise ValueError(f"laeo.sigma_deg must be positive and finite, got {sigma_deg}")

    missing = {
        "theta_A": np.nan,
        "theta_B": np.nan,
        "p_A": np.nan,
        "p_B": np.nan,
        "laeo_score": np.nan,
    }
    if head_a is None or head_b is None:
        return missing

    position_a = np.asarray(head_a.position_3d, dtype=float).reshape(-1)
    position_b = np.asarray(head_b.position_3d, dtype=float).reshape(-1)
    if position_a.size != 3 or position_b.size != 3:
        return missing
    a_to_b = position_b - position_a
    b_to_a = -a_to_b
    theta_a = angle_degrees(head_a.gaze_direction_3d, a_to_b)
    theta_b = angle_degrees(head_b.gaze_direction_3d, b_to_a)
    p_a = float(np.exp(-(theta_a ** 2) / (2 * sigma_deg ** 2))) if np.isfinite(theta_a) else np.nan
    p_b = float(np.exp(-(theta_b ** 2) / (2 * sigma_deg ** 2))) if np.isfinite(theta_b) else np.nan
    score = float(p_a * p_b) if np.isfinite([p_a, p_b]).all() else np.nan
    return {
        "theta_A": theta_a,
        "theta_B": theta_b,
        "p_A": p_a,
        "p_B": p_b,
        "laeo_score": score,
    }


def laeo_frame_row(
    frame_idx: int,
    timestamp: float,
    camera: str,
    performer_a: str,
    performer_b: str,
    head_a: HeadPose | None,
    head_b: HeadPose | None,
    sigma_deg: float,
) -> dict[str, Any]:
    """Build an auditable LAEO output row for one camera frame."""
    return {
        "frame_idx": frame_idx,
        "timestamp": timestamp,
        "time_sec": timestamp,
        "camera": camera,
        "performer_A": performer_a,
        "performer_B": performer_b,
        **laeo_metrics(head_a, head_b, sigma_deg),
    }


def _kernel(method: str, radius: int, gaussian_sigma_frames: float) -> np.ndarray:
    if radius < 0:
        raise ValueError(f"laeo.smoothing.radius_frames must be non-negative, got {radius}")
    if method == "moving_average":
        return np.ones(2 * radius + 1, dtype=float)
    if method == "gaussian":
        if not np.isfinite(gaussian_sigma_frames) or gaussian_sigma_frames <= 0:
            raise ValueError(
                "laeo.smoothing.gaussian_sigma_frames must be positive and finite, "
                f"got {gaussian_sigma_frames}"
            )
        offsets = np.arange(-radius, radius + 1, dtype=float)
        return np.exp(-(offsets ** 2) / (2 * gaussian_sigma_frames ** 2))
    raise ValueError(
        f"Unsupported laeo.smoothing.method={method!r}; use 'gaussian' or 'moving_average'"
    )


def _smooth_valid_runs(frame_indices: np.ndarray, scores: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Smooth contiguous valid tracks without filling or bridging missing frames."""
    result = np.full(len(scores), np.nan, dtype=float)
    valid = np.isfinite(scores)
    starts = np.flatnonzero(valid & np.r_[True, (~valid[:-1]) | (np.diff(frame_indices) != 1)])
    for start in starts:
        end = start + 1
        while end < len(scores) and valid[end] and frame_indices[end] == frame_indices[end - 1] + 1:
            end += 1
        values = scores[start:end]
        radius = len(kernel) // 2
        padded_values = np.pad(values, (radius, radius), mode="constant")
        padded_weights = np.pad(np.ones(len(values)), (radius, radius), mode="constant")
        numerator = np.convolve(padded_values, kernel, mode="valid")
        denominator = np.convolve(padded_weights, kernel, mode="valid")
        result[start:end] = numerator / denominator
    return result


def _interpolate_short_gaps(
    frame_indices: np.ndarray,
    scores: np.ndarray,
    max_gap_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill short, bounded NaN runs on an otherwise contiguous frame track."""
    if max_gap_frames < 0:
        raise ValueError(
            "laeo.smoothing.max_gap_frames must be non-negative, "
            f"got {max_gap_frames}"
        )
    interpolated = scores.copy()
    filled = np.zeros(len(scores), dtype=bool)
    if max_gap_frames == 0:
        return interpolated, filled

    valid = np.isfinite(scores)
    index = 0
    while index < len(scores):
        if valid[index]:
            index += 1
            continue
        start = index
        while index < len(scores) and not valid[index]:
            index += 1
        end = index
        gap_length = end - start
        left = start - 1
        right = end
        bounded = left >= 0 and right < len(scores) and valid[left] and valid[right]
        contiguous = bounded and np.all(np.diff(frame_indices[left:right + 1]) == 1)
        if contiguous and gap_length <= max_gap_frames:
            interpolated[start:end] = np.linspace(
                scores[left], scores[right], gap_length + 2, dtype=float
            )[1:-1]
            filled[start:end] = True
    return interpolated, filled


def _remove_short_runs(frame_indices: np.ndarray, scores: np.ndarray, minimum_frames: int) -> np.ndarray:
    """Invalidate short face tracks before they can override the wide-camera score."""
    if minimum_frames <= 1:
        return scores.copy()
    result = scores.copy()
    valid = np.isfinite(scores)
    starts = np.flatnonzero(valid & np.r_[True, (~valid[:-1]) | (np.diff(frame_indices) != 1)])
    for start in starts:
        end = start + 1
        while end < len(scores) and valid[end] and frame_indices[end] == frame_indices[end - 1] + 1:
            end += 1
        if end - start < minimum_frames:
            result[start:end] = np.nan
    return result


def _reference_angle_track(
    heads: pd.DataFrame,
    performer: str,
    config: dict[str, Any],
    smoothing: dict[str, Any],
    minimum_frames: int,
) -> pd.DataFrame:
    """Score one close-camera track against its empirical partner-facing pose."""
    columns = [
        "frame_idx", "close_yaw_error_deg", "close_pitch_error_deg",
        "close_reference_error", "p_close_raw", "p_close_smoothed",
    ]
    try:
        camera = str(config["camera"])
        reference_yaw = float(config["yaw_deg"])
        reference_pitch = float(config["pitch_deg"])
        sigma_yaw = float(config.get("sigma_yaw_deg", 15.0))
        sigma_pitch = float(config.get("sigma_pitch_deg", 10.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid close reference for {performer}: {config}") from exc
    if not np.isfinite([reference_yaw, reference_pitch, sigma_yaw, sigma_pitch]).all():
        raise ValueError(f"Close reference for {performer} must contain finite values")
    if sigma_yaw <= 0 or sigma_pitch <= 0:
        raise ValueError(f"Close-reference sigmas for {performer} must be positive")

    selected = heads[
        heads["camera"].eq(camera) & heads["performer"].eq(performer)
    ].sort_values("frame_idx").copy()
    if selected.empty:
        return pd.DataFrame(columns=columns)
    yaw_error = (selected["yaw_deg"].astype(float) - reference_yaw + 180.0) % 360.0 - 180.0
    pitch_error = selected["pitch_deg"].astype(float) - reference_pitch
    valid = np.isfinite(yaw_error) & np.isfinite(pitch_error)
    if "unknown_reason" in selected:
        valid &= ~selected["unknown_reason"].eq("head_pose_angle_outlier")
    normalized_error = np.hypot(yaw_error / sigma_yaw, pitch_error / sigma_pitch)
    probability = np.where(valid, np.exp(-0.5 * normalized_error ** 2), np.nan)
    frame_indices = selected["frame_idx"].to_numpy(dtype=int)
    probability = _remove_short_runs(frame_indices, probability, minimum_frames)
    kernel = _kernel(
        str(smoothing.get("method", "gaussian")),
        int(smoothing.get("radius_frames", 10)),
        float(smoothing.get("gaussian_sigma_frames", 4.0)),
    )
    smoothed = _smooth_valid_runs(frame_indices, probability, kernel)
    return pd.DataFrame({
        "frame_idx": frame_indices,
        "close_yaw_error_deg": np.where(np.isfinite(probability), yaw_error, np.nan),
        "close_pitch_error_deg": np.where(np.isfinite(probability), pitch_error, np.nan),
        "close_reference_error": np.where(np.isfinite(probability), normalized_error, np.nan),
        "p_close_raw": probability,
        "p_close_smoothed": smoothed,
    })


def fuse_close_reference_scores(
    wide_table: pd.DataFrame,
    heads: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Fuse smoothed close-view evidence with clean wide evidence and handle either fallback."""
    config = config or {}
    result = wide_table.copy()
    sigma_deg = float(config.get("sigma_deg", 25.0))
    if not np.isfinite(sigma_deg) or sigma_deg <= 0:
        raise ValueError(f"laeo.sigma_deg must be positive and finite, got {sigma_deg}")
    for letter in ("A", "B"):
        wide_column = f"p_{letter}_wide"
        theta_column = f"theta_{letter}"
        if theta_column in result:
            theta = result[theta_column].astype(float)
            result[wide_column] = np.where(
                np.isfinite(theta), np.exp(-(theta ** 2) / (2 * sigma_deg ** 2)), np.nan
            )
        elif wide_column not in result:
            result[wide_column] = result[f"p_{letter}"]

    # A PnP angle outlier must not contribute through either the wide or close path.
    if "unknown_reason" in heads:
        outliers = heads[heads["unknown_reason"].eq("head_pose_angle_outlier")]
        bad = set(zip(outliers["frame_idx"], outliers["camera"], outliers["performer"]))
        for letter in ("A", "B"):
            is_bad = [
                (frame, camera, performer) in bad
                for frame, camera, performer in zip(
                    result["frame_idx"], result["camera"], result[f"performer_{letter}"]
                )
            ]
            result.loc[is_bad, f"p_{letter}_wide"] = np.nan
    result["laeo_score_wide"] = result["p_A_wide"] * result["p_B_wide"]

    close = config.get("close_reference", {})
    close_enabled = bool(close.get("enabled", False)) if isinstance(close, dict) else False
    profiles = close.get("performers", {}) if close_enabled else {}
    close_smoothing = close.get("smoothing", config.get("smoothing", {})) if close_enabled else {}
    minimum_frames = int(close.get("minimum_track_frames", 3)) if close_enabled else 1
    close_weight = float(close.get("weight_when_both", 0.5)) if close_enabled else 0.5
    if minimum_frames <= 0:
        raise ValueError("laeo.close_reference.minimum_track_frames must be positive")
    if not np.isfinite(close_weight) or not 0 <= close_weight <= 1:
        raise ValueError("laeo.close_reference.weight_when_both must be between 0 and 1")

    for letter in ("A", "B"):
        for suffix in (
            "close_yaw_error_deg", "close_pitch_error_deg", "close_reference_error",
            "p_close_raw", "p_close_smoothed",
        ):
            result[f"{suffix}_{letter}"] = np.nan
        performers = result[f"performer_{letter}"].dropna().unique()
        for performer in performers:
            profile = profiles.get(str(performer)) if isinstance(profiles, dict) else None
            if not isinstance(profile, dict):
                continue
            track = _reference_angle_track(
                heads, str(performer), profile, close_smoothing, minimum_frames
            ).set_index("frame_idx")
            selected = result[f"performer_{letter}"].eq(performer)
            for suffix in (
                "close_yaw_error_deg", "close_pitch_error_deg", "close_reference_error",
                "p_close_raw", "p_close_smoothed",
            ):
                result.loc[selected, f"{suffix}_{letter}"] = result.loc[
                    selected, "frame_idx"
                ].map(track[suffix])

        close_probability = result[f"p_close_smoothed_{letter}"]
        wide_probability = result[f"p_{letter}_wide"]
        both = close_probability.notna() & wide_probability.notna()
        fused_probability = close_probability.combine_first(wide_probability)
        fused_probability.loc[both] = (
            close_probability.loc[both].pow(close_weight)
            * wide_probability.loc[both].pow(1.0 - close_weight)
        )
        result[f"p_{letter}"] = fused_probability
        result[f"p_{letter}_source"] = np.select(
            [both, close_probability.notna(), wide_probability.notna()],
            ["blend", "close", "wide"],
            default="missing",
        )

    result["laeo_score"] = result["p_A"] * result["p_B"]
    return smooth_laeo_scores(result, config.get("smoothing", {}))


def smooth_laeo_scores(table: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Interpolate short gaps, then add a centered score while retaining the raw score."""
    config = config or {}
    method = str(config.get("method", "gaussian"))
    radius = int(config.get("radius_frames", 10))
    gaussian_sigma_frames = float(config.get("gaussian_sigma_frames", 4.0))
    max_gap_frames = int(config.get("max_gap_frames", 0))
    kernel = _kernel(method, radius, gaussian_sigma_frames)
    if max_gap_frames < 0:
        raise ValueError(
            "laeo.smoothing.max_gap_frames must be non-negative, "
            f"got {max_gap_frames}"
        )

    result = table.copy()
    result["laeo_score_interpolated"] = result.get("laeo_score", np.nan)
    result["laeo_score_was_interpolated"] = False
    result["laeo_score_smoothed"] = np.nan
    if result.empty:
        return result
    required = {"frame_idx", "camera", "performer_A", "performer_B", "laeo_score"}
    missing = required - set(result.columns)
    if missing:
        raise ValueError(f"LAEO table is missing columns: {sorted(missing)}")
    groups = result.groupby(["camera", "performer_A", "performer_B"], sort=False, dropna=False)
    for _, indices in groups.groups.items():
        ordered = result.loc[indices].sort_values("frame_idx")
        frame_indices = ordered["frame_idx"].to_numpy(dtype=int)
        interpolated, filled = _interpolate_short_gaps(
            frame_indices,
            ordered["laeo_score"].to_numpy(dtype=float),
            max_gap_frames,
        )
        smoothed = _smooth_valid_runs(
            frame_indices,
            interpolated,
            kernel,
        )
        result.loc[ordered.index, "laeo_score_interpolated"] = interpolated
        result.loc[ordered.index, "laeo_score_was_interpolated"] = filled
        result.loc[ordered.index, "laeo_score_smoothed"] = smoothed
    return result.sort_values(["frame_idx", "camera", "performer_A", "performer_B"]).reset_index(drop=True)
