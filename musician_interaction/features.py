from __future__ import annotations

import numpy as np
import pandas as pd


BODY_INDEX = {
    "head": [0],
    "left_wrist": [9],
    "right_wrist": [10],
    "upper_body": [5, 6, 11, 12],
}

UPPER_BODY_KEYPOINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")


def _smoothing_kernel(config: dict) -> np.ndarray:
    method = str(config.get("method", "gaussian"))
    radius = int(config.get("radius_frames", 3))
    if radius < 0:
        raise ValueError(f"motion smoothing radius_frames must be non-negative, got {radius}")
    offsets = np.arange(-radius, radius + 1, dtype=float)
    if method == "moving_average":
        return np.ones(len(offsets), dtype=float)
    if method == "gaussian":
        sigma = float(config.get("gaussian_sigma_frames", 1.5))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError(
                "motion smoothing gaussian_sigma_frames must be positive and finite"
            )
        return np.exp(-(offsets ** 2) / (2 * sigma ** 2))
    raise ValueError(f"Unsupported motion smoothing method: {method}")


def _smooth_contiguous_values(frame_indices: np.ndarray, values: np.ndarray,
                              valid: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Smooth only within consecutive valid runs; never fill or bridge missing frames."""
    result = np.full(len(values), np.nan, dtype=float)
    radius = len(kernel) // 2
    index = 0
    while index < len(values):
        if not valid[index]:
            index += 1
            continue
        end = index + 1
        while (
            end < len(values)
            and valid[end]
            and frame_indices[end] == frame_indices[end - 1] + 1
        ):
            end += 1
        for current in range(index, end):
            left = max(index, current - radius)
            right = min(end, current + radius + 1)
            kernel_left = radius - (current - left)
            weights = kernel[kernel_left:kernel_left + right - left]
            result[current] = float(np.average(values[left:right], weights=weights))
        index = end
    return result


def _body_scale_2d(points: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shoulder_mid = (points["left_shoulder"] + points["right_shoulder"]) / 2
    hip_mid = (points["left_hip"] + points["right_hip"]) / 2
    shoulder_width = np.linalg.norm(
        points["left_shoulder"] - points["right_shoulder"], axis=1
    )
    torso_length = np.linalg.norm(shoulder_mid - hip_mid, axis=1)
    return shoulder_width, torso_length, (shoulder_width + torso_length) / 2


def upper_body_motion_from_keypoints(
    keypoints: pd.DataFrame,
    fps: float,
    frame_sizes: dict[str, tuple[int, int]],
    score_threshold: float = .3,
    config: dict | None = None,
) -> pd.DataFrame:
    """Build robust 2D torso motion from a fixed four-keypoint configuration."""
    if keypoints.empty:
        return pd.DataFrame()
    config = config or {}
    minimum_scale = float(config.get("minimum_body_scale_px", 20.0))
    if not np.isfinite(minimum_scale) or minimum_scale <= 0:
        raise ValueError("minimum_body_scale_px must be positive and finite")
    kernel = _smoothing_kernel(config.get("smoothing", {}))
    selected = keypoints[keypoints["keypoint"].isin(UPPER_BODY_KEYPOINTS)]
    rows = []
    for (camera, performer), data in selected.groupby(["camera", "performer"], sort=False):
        base = data[["frame_idx", "time_sec"]].drop_duplicates("frame_idx").sort_values("frame_idx")
        if base.empty:
            continue
        frame_indices = base["frame_idx"].to_numpy(dtype=int)
        points: dict[str, np.ndarray] = {}
        scores: dict[str, np.ndarray] = {}
        for name in UPPER_BODY_KEYPOINTS:
            point_data = data[data["keypoint"].eq(name)].drop_duplicates("frame_idx").set_index("frame_idx")
            points[name] = np.column_stack([
                base["frame_idx"].map(point_data["x"]).to_numpy(dtype=float),
                base["frame_idx"].map(point_data["y"]).to_numpy(dtype=float),
            ])
            scores[name] = base["frame_idx"].map(point_data["score"]).to_numpy(dtype=float)
        all_valid = np.ones(len(base), dtype=bool)
        for name in UPPER_BODY_KEYPOINTS:
            all_valid &= np.isfinite(points[name]).all(axis=1)
            all_valid &= np.isfinite(scores[name]) & (scores[name] >= score_threshold)
        center = np.mean(np.stack([points[name] for name in UPPER_BODY_KEYPOINTS]), axis=0)
        shoulder_width, torso_length, body_scale = _body_scale_2d(points)
        all_valid &= np.isfinite(body_scale) & (body_scale >= minimum_scale)
        center[~all_valid] = np.nan
        shoulder_width[~all_valid] = np.nan
        torso_length[~all_valid] = np.nan
        body_scale[~all_valid] = np.nan
        x_smoothed = _smooth_contiguous_values(
            frame_indices, center[:, 0], all_valid, kernel
        )
        y_smoothed = _smooth_contiguous_values(
            frame_indices, center[:, 1], all_valid, kernel
        )
        scale_smoothed = _smooth_contiguous_values(
            frame_indices, body_scale, all_valid, kernel
        )
        consecutive = np.r_[False, np.diff(frame_indices) == 1]
        valid_speed = (
            consecutive
            & np.isfinite(x_smoothed) & np.isfinite(y_smoothed)
            & np.isfinite(np.r_[np.nan, x_smoothed[:-1]])
            & np.isfinite(np.r_[np.nan, y_smoothed[:-1]])
        )
        displacement = np.hypot(
            np.diff(x_smoothed, prepend=np.nan), np.diff(y_smoothed, prepend=np.nan)
        )
        speed_px = np.where(valid_speed, displacement * fps, np.nan)
        scale_reference = str(config.get("scale_reference", "track_median"))
        if scale_reference == "track_median":
            reference_value = float(np.nanmedian(body_scale))
            pair_scale = np.full(len(base), reference_value)
        elif scale_reference == "framewise":
            reference_value = np.nan
            pair_scale = (scale_smoothed + np.r_[np.nan, scale_smoothed[:-1]]) / 2
        else:
            raise ValueError(f"Unsupported body scale_reference: {scale_reference}")
        speed_body_scale = np.where(valid_speed, speed_px / pair_scale, np.nan)
        width, height = frame_sizes[camera]
        diagonal = float(np.hypot(width, height))
        mean_score = np.mean(np.column_stack(list(scores.values())), axis=1)
        for index, frame_idx in enumerate(frame_indices):
            rows.append({
                "frame_idx": frame_idx,
                "time_sec": float(base["time_sec"].iloc[index]),
                "camera": camera,
                "performer": performer,
                "feature": "upper_body",
                "x": center[index, 0],
                "y": center[index, 1],
                "x_smoothed": x_smoothed[index],
                "y_smoothed": y_smoothed[index],
                "score": mean_score[index] if all_valid[index] else np.nan,
                "frame_width": width,
                "frame_height": height,
                "all_four_keypoints_valid": bool(all_valid[index]),
                "shoulder_width_px": shoulder_width[index],
                "torso_length_px": torso_length[index],
                "body_scale_px": body_scale[index],
                "body_scale_smoothed_px": scale_smoothed[index],
                "body_scale_reference_px": (
                    reference_value if scale_reference == "track_median" else pair_scale[index]
                ),
                "speed_px_s": speed_px[index],
                "speed_frame_diagonal_s": speed_px[index] / diagonal,
                "speed_body_scale_s": speed_body_scale[index],
                "speed_norm_s": speed_body_scale[index],
                "normalization_method": "mean_shoulder_width_and_torso_length",
                "scale_reference": scale_reference,
                "smoothing_method": str(config.get("smoothing", {}).get("method", "gaussian")),
            })
    return pd.DataFrame(rows)


def upper_body_motion_from_3d(
    points_3d: pd.DataFrame,
    fps: float,
    config: dict | None = None,
) -> pd.DataFrame:
    """Build camera-independent torso motion when calibrated multi-view 3D exists."""
    if points_3d.empty:
        return pd.DataFrame()
    config = config or {}
    minimum_scale = float(config.get("minimum_body_scale_m", .05))
    kernel = _smoothing_kernel(config.get("smoothing", {}))
    selected = points_3d[points_3d["keypoint"].isin(UPPER_BODY_KEYPOINTS)]
    rows = []
    for performer, data in selected.groupby("performer", sort=False):
        base = data[["frame_idx", "time_sec"]].drop_duplicates("frame_idx").sort_values("frame_idx")
        frame_indices = base["frame_idx"].to_numpy(dtype=int)
        points = {}
        valid = np.ones(len(base), dtype=bool)
        for name in UPPER_BODY_KEYPOINTS:
            point_data = data[data["keypoint"].eq(name)].drop_duplicates("frame_idx").set_index("frame_idx")
            points[name] = np.column_stack([
                base["frame_idx"].map(point_data[axis]).to_numpy(dtype=float)
                for axis in ("x_m", "y_m", "z_m")
            ])
            valid &= np.isfinite(points[name]).all(axis=1)
        center = np.mean(np.stack([points[name] for name in UPPER_BODY_KEYPOINTS]), axis=0)
        shoulder_width, torso_length, body_scale = _body_scale_2d(points)
        valid &= np.isfinite(body_scale) & (body_scale >= minimum_scale)
        center[~valid] = np.nan
        body_scale[~valid] = np.nan
        smoothed = np.column_stack([
            _smooth_contiguous_values(frame_indices, center[:, axis], valid, kernel)
            for axis in range(3)
        ])
        scale_smoothed = _smooth_contiguous_values(frame_indices, body_scale, valid, kernel)
        consecutive = np.r_[False, np.diff(frame_indices) == 1]
        displacement = np.linalg.norm(np.diff(smoothed, axis=0, prepend=np.nan), axis=1)
        valid_speed = consecutive & np.isfinite(displacement)
        speed_m = np.where(valid_speed, displacement * fps, np.nan)
        scale_reference = str(config.get("scale_reference", "track_median"))
        if scale_reference == "track_median":
            reference_value = float(np.nanmedian(body_scale))
            pair_scale = np.full(len(base), reference_value)
        elif scale_reference == "framewise":
            reference_value = np.nan
            pair_scale = (scale_smoothed + np.r_[np.nan, scale_smoothed[:-1]]) / 2
        else:
            raise ValueError(f"Unsupported body scale_reference: {scale_reference}")
        speed_normalized = np.where(valid_speed, speed_m / pair_scale, np.nan)
        for index, frame_idx in enumerate(frame_indices):
            rows.append({
                "frame_idx": frame_idx, "time_sec": float(base["time_sec"].iloc[index]),
                "camera": "triangulated_3d", "performer": performer, "feature": "upper_body",
                "x": center[index, 0], "y": center[index, 1], "z": center[index, 2],
                "x_smoothed": smoothed[index, 0], "y_smoothed": smoothed[index, 1],
                "z_smoothed": smoothed[index, 2], "all_four_keypoints_valid": bool(valid[index]),
                "shoulder_width_m": shoulder_width[index] if valid[index] else np.nan,
                "torso_length_m": torso_length[index] if valid[index] else np.nan,
                "body_scale_m": body_scale[index], "body_scale_smoothed_m": scale_smoothed[index],
                "body_scale_reference_m": (
                    reference_value if scale_reference == "track_median" else pair_scale[index]
                ),
                "speed_m_s": speed_m[index], "speed_body_scale_s": speed_normalized[index],
                "speed_norm_s": speed_normalized[index],
                "normalization_method": "3d_mean_shoulder_width_and_torso_length",
                "scale_reference": scale_reference,
                "smoothing_method": str(config.get("smoothing", {}).get("method", "gaussian")),
            })
    return pd.DataFrame(rows)


def positions_to_motion(positions: pd.DataFrame, fps: float) -> pd.DataFrame:
    """Create framewise 2D speeds without bridging missing or nonconsecutive frames."""
    if positions.empty:
        return positions.copy()
    output = positions.sort_values(["camera", "performer", "feature", "frame_idx"]).copy()
    groups = output.groupby(["camera", "performer", "feature"], sort=False)
    dx = groups["x"].diff()
    dy = groups["y"].diff()
    frame_step = groups["frame_idx"].diff()
    valid = frame_step.eq(1) & output["x"].notna() & output["y"].notna()
    output["speed_px_s"] = np.where(valid, np.hypot(dx, dy) * fps, np.nan)
    diagonal = np.hypot(output["frame_width"], output["frame_height"])
    output["speed_norm_s"] = output["speed_px_s"] / diagonal
    return output


def lagged_correlation(
    first: np.ndarray, second: np.ndarray, max_lag_frames: int, min_samples: int = 20
) -> pd.DataFrame:
    rows = []
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag < 0:
            a, b = first[-lag:], second[:lag]
        elif lag > 0:
            a, b = first[:-lag], second[lag:]
        else:
            a, b = first, second
        valid = np.isfinite(a) & np.isfinite(b)
        corr = (np.corrcoef(a[valid], b[valid])[0, 1]
                if valid.sum() >= min_samples and np.std(a[valid]) > 0 and np.std(b[valid]) > 0
                else np.nan)
        rows.append({"lag_frames": lag, "correlation": corr, "n_samples": int(valid.sum())})
    return pd.DataFrame(rows)


def all_performer_cross_correlations(
    motion: pd.DataFrame, fps: float, max_lag_sec: float, performers: list[str],
    cameras: dict[str, str],
) -> pd.DataFrame:
    """All unordered pairs, preserving missing frames and excluding scene boundaries."""
    from itertools import combinations

    if not performers or len(set(performers)) != len(performers):
        raise ValueError("performers must contain distinct IDs")
    if set(cameras) != set(performers):
        raise ValueError("cameras must define one source camera per performer")
    upper = motion[motion["feature"].eq("upper_body")]
    series = {}
    frames = np.arange(int(upper.frame_idx.min()), int(upper.frame_idx.max()) + 1)
    for role in performers:
        data = upper[upper.performer.eq(role) & upper.camera.eq(cameras[role])]
        series[role] = data.drop_duplicates("frame_idx").set_index("frame_idx").reindex(frames)
    results = []
    for first, second in combinations(performers, 2):
        a = series[first].speed_norm_s.to_numpy()
        b = series[second].speed_norm_s.to_numpy()
        sa = series[first].get("scene_id", pd.Series(0, index=frames)).to_numpy()
        sb = series[second].get("scene_id", pd.Series(0, index=frames)).to_numpy()
        for lag in range(-int(round(max_lag_sec * fps)), int(round(max_lag_sec * fps)) + 1):
            if lag > 0:
                av, bv, asc, bsc = a[:-lag], b[lag:], sa[:-lag], sb[lag:]
            elif lag < 0:
                av, bv, asc, bsc = a[-lag:], b[:lag], sa[-lag:], sb[:lag]
            else:
                av, bv, asc, bsc = a, b, sa, sb
            valid = np.isfinite(av) & np.isfinite(bv) & (asc == bsc)
            count = int(valid.sum())
            correlation = (float(np.corrcoef(av[valid], bv[valid])[0, 1])
                           if count >= 20 and np.std(av[valid]) > 0 and np.std(bv[valid]) > 0 else np.nan)
            results.append({"camera": f"{first}__{second}", "performer_a": first,
                            "performer_b": second, "camera_a": cameras[first], "camera_b": cameras[second],
                            "lag_frames": lag, "lag_sec": lag / fps, "correlation": correlation,
                            "n_samples": count, "positive_lag_meaning": f"{second} follows {first}"})
    return pd.DataFrame(results, columns=["camera", "performer_a", "performer_b", "camera_a", "camera_b",
                                         "lag_frames", "lag_sec", "correlation", "n_samples", "positive_lag_meaning"])


def performer_cross_correlations(
    motion: pd.DataFrame,
    fps: float,
    max_lag_sec: float,
    config: dict | None = None,
) -> pd.DataFrame:
    rows = []
    subset = motion[motion["feature"] == "upper_body"]
    config = config or {}
    source_cameras = config.get("cameras", {})
    if config.get("performers"):
        return all_performer_cross_correlations(motion, fps, max_lag_sec, config["performers"], source_cameras)
    if source_cameras:
        required = {"guitarist", "bassist"}
        if set(source_cameras) != required:
            raise ValueError(
                "analysis.performer_cross_correlation.cameras must define "
                "exactly guitarist and bassist"
            )
        series = {}
        for performer in ("guitarist", "bassist"):
            selected = subset[
                subset["camera"].eq(source_cameras[performer])
                & subset["performer"].eq(performer)
            ].drop_duplicates("frame_idx")
            series[performer] = selected.set_index("frame_idx")["speed_norm_s"]
        available = [values.index for values in series.values() if not values.empty]
        if len(available) != 2:
            return pd.DataFrame(columns=[
                "camera", "guitarist_camera", "bassist_camera", "lag_frames", "lag_sec",
                "correlation", "n_samples", "positive_lag_meaning",
            ])
        full_index = np.arange(
            min(int(index.min()) for index in available),
            max(int(index.max()) for index in available) + 1,
        )
        result = lagged_correlation(
            series["guitarist"].reindex(full_index).to_numpy(),
            series["bassist"].reindex(full_index).to_numpy(),
            int(round(max_lag_sec * fps)),
        )
        result.insert(0, "camera", str(config.get("label", "close_pair")))
        result.insert(1, "guitarist_camera", source_cameras["guitarist"])
        result.insert(2, "bassist_camera", source_cameras["bassist"])
        result["lag_sec"] = result["lag_frames"] / fps
        result["positive_lag_meaning"] = "bassist follows guitarist"
        return result
    for camera, camera_data in subset.groupby("camera"):
        pivot = camera_data.pivot_table(index="frame_idx", columns="performer", values="speed_norm_s")
        if not {"guitarist", "bassist"}.issubset(pivot.columns):
            continue
        full_index = np.arange(int(pivot.index.min()), int(pivot.index.max()) + 1)
        pivot = pivot.reindex(full_index)
        result = lagged_correlation(
            pivot["guitarist"].to_numpy(), pivot["bassist"].to_numpy(), int(round(max_lag_sec * fps))
        )
        result.insert(0, "camera", camera)
        result["lag_sec"] = result["lag_frames"] / fps
        result["positive_lag_meaning"] = "bassist follows guitarist"
        rows.append(result)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["camera", "lag_frames", "lag_sec", "correlation", "n_samples", "positive_lag_meaning"]
    )


def audio_motion_correlations(
    motion: pd.DataFrame, audio_framewise: pd.DataFrame, fps: float, max_lag_sec: float
) -> pd.DataFrame:
    rows = []
    audio = audio_framewise.set_index("frame_idx")["spectral_flux"]
    for keys, data in motion.groupby(["camera", "performer", "feature"]):
        signal = data.set_index("frame_idx")["speed_norm_s"]
        index = audio.index.union(signal.index)
        result = lagged_correlation(
            audio.reindex(index).to_numpy(), signal.reindex(index).to_numpy(), int(round(max_lag_sec * fps))
        )
        result[["camera", "performer", "feature"]] = keys
        result["lag_sec"] = result["lag_frames"] / fps
        result["positive_lag_meaning"] = "motion follows audio"
        rows.append(result)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def event_triggered_average(
    motion: pd.DataFrame, onset_times: np.ndarray, fps: float, window_sec: float
) -> pd.DataFrame:
    radius = int(round(window_sec * fps))
    offsets = np.arange(-radius, radius + 1)
    rows = []
    for keys, data in motion.groupby(["camera", "performer", "feature"]):
        series = data.set_index("frame_idx")["speed_norm_s"]
        event_frames = np.rint(onset_times * fps).astype(int)
        samples = np.full((len(event_frames), len(offsets)), np.nan)
        for event_idx, center in enumerate(event_frames):
            samples[event_idx] = series.reindex(center + offsets).to_numpy()
        count = np.sum(np.isfinite(samples), axis=0)
        totals = np.nansum(samples, axis=0)
        mean = np.divide(totals, count, out=np.full(len(offsets), np.nan), where=count > 0)
        for offset, value, n in zip(offsets, mean, count):
            rows.append({"camera": keys[0], "performer": keys[1], "feature": keys[2],
                         "offset_sec": offset / fps, "mean_speed_norm_s": value,
                         "n_events": int(n)})
    return pd.DataFrame(rows)


def _orientation_degrees(x0: pd.Series, y0: pd.Series, x1: pd.Series, y1: pd.Series) -> pd.Series:
    """Image-plane orientation with positive angles pointing upward."""
    return pd.Series(np.degrees(np.arctan2(-(y1 - y0), x1 - x0)), index=x0.index)


def _rolling_oscillation(
    values: np.ndarray, fps: float, window_frames: int, min_hz: float, max_hz: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dominant = np.full(len(values), np.nan)
    power_ratio = np.full(len(values), np.nan)
    rms = np.full(len(values), np.nan)
    if window_frames < 4 or len(values) < window_frames:
        return dominant, power_ratio, rms
    half = window_frames // 2
    for center in range(half, len(values) - (window_frames - half) + 1):
        start = center - half
        segment = values[start:start + window_frames]
        valid = np.isfinite(segment)
        if valid.sum() < max(4, int(np.ceil(window_frames * .8))):
            continue
        sample_index = np.arange(window_frames)
        filled = np.interp(sample_index, sample_index[valid], segment[valid])
        unwrapped = np.degrees(np.unwrap(np.radians(filled)))
        trend = np.polyval(np.polyfit(sample_index, unwrapped, 1), sample_index)
        centered = unwrapped - trend
        rms[center] = float(np.sqrt(np.mean(centered ** 2)))
        frequencies = np.fft.rfftfreq(window_frames, d=1.0 / fps)
        power = np.abs(np.fft.rfft(centered)) ** 2
        positive = frequencies > 0
        band = (frequencies >= min_hz) & (frequencies <= max_hz)
        total = float(np.sum(power[positive]))
        if total <= 0 or not band.any():
            continue
        band_power = power[band]
        power_ratio[center] = float(np.sum(band_power) / total)
        dominant[center] = float(frequencies[band][int(np.argmax(band_power))])
    return dominant, power_ratio, rms


def instrument_pose_motion(
    instruments: pd.DataFrame,
    fps: float,
    oscillation_window_sec: float = 1.0,
    oscillation_min_hz: float = 3.0,
    oscillation_max_hz: float = 9.0,
    oscillation_min_power_ratio: float = .5,
    oscillation_min_rms_deg: float = .5,
    rise_velocity_threshold_norm_s: float = .02,
    rise_smoothing_sec: float = .2,
) -> pd.DataFrame:
    """Convert five instrument points into orientation, height and visual oscillation signals."""
    columns = [
        "camera", "instrument", "frame_idx", "time_sec", "frame_width", "frame_height",
        "body_center_x", "body_center_y", "head_tip_x", "head_tip_y",
        "axis_angle_deg", "neck_angle_deg", "length_norm", "head_tip_height_norm",
        "body_center_height_norm", "head_tip_relative_height_norm",
        "body_center_vertical_speed_norm_s", "head_tip_vertical_speed_norm_s",
        "head_tip_vertical_speed_smoothed_norm_s",
        "axis_angular_velocity_deg_s", "neck_angular_velocity_deg_s",
        "oscillation_frequency_hz", "oscillation_band_power_ratio", "oscillation_rms_deg",
        "rise_candidate", "visual_vibrato_candidate",
    ]
    if instruments.empty:
        return pd.DataFrame(columns=columns)
    required_dimensions = {"frame_width", "frame_height"}
    if not required_dimensions.issubset(instruments.columns):
        raise ValueError("Instrument table needs frame_width and frame_height for normalized motion")
    rows = []
    point_names = ("body_center", "bridge", "neck_joint", "nut", "head_tip")
    for (camera, instrument), data in instruments.groupby(["camera", "instrument"], sort=False):
        index_columns = ["frame_idx", "time_sec", "frame_width", "frame_height"]
        output = data[index_columns].drop_duplicates("frame_idx").sort_values("frame_idx").copy()
        output["camera"] = camera
        output["instrument"] = instrument
        for point in point_names:
            point_data = data[data["keypoint"] == point].drop_duplicates("frame_idx").set_index("frame_idx")
            for value in ("x", "y", "score"):
                output[f"{point}_{value}"] = output["frame_idx"].map(point_data[value])
        output["axis_angle_deg"] = _orientation_degrees(
            output["body_center_x"], output["body_center_y"], output["head_tip_x"], output["head_tip_y"]
        )
        output["neck_angle_deg"] = _orientation_degrees(
            output["neck_joint_x"], output["neck_joint_y"], output["head_tip_x"], output["head_tip_y"]
        )
        diagonal = np.hypot(output["frame_width"], output["frame_height"])
        output["length_norm"] = np.hypot(
            output["head_tip_x"] - output["body_center_x"],
            output["head_tip_y"] - output["body_center_y"],
        ) / diagonal
        output["head_tip_height_norm"] = 1.0 - output["head_tip_y"] / output["frame_height"]
        output["body_center_height_norm"] = 1.0 - output["body_center_y"] / output["frame_height"]
        output["head_tip_relative_height_norm"] = (
            output["body_center_y"] - output["head_tip_y"]
        ) / diagonal
        frame_step = output["frame_idx"].diff()
        consecutive = frame_step.eq(1)
        for point in ("body_center", "head_tip"):
            velocity = -output[f"{point}_y"].diff() * fps / diagonal
            output[f"{point}_vertical_speed_norm_s"] = np.where(consecutive, velocity, np.nan)
        for angle in ("axis", "neck"):
            delta = output[f"{angle}_angle_deg"].diff()
            wrapped = (delta + 180.0) % 360.0 - 180.0
            output[f"{angle}_angular_velocity_deg_s"] = np.where(consecutive, wrapped * fps, np.nan)
        frequency, ratio, rms = _rolling_oscillation(
            output["neck_angle_deg"].to_numpy(), fps,
            max(4, int(round(oscillation_window_sec * fps))), oscillation_min_hz, oscillation_max_hz,
        )
        output["oscillation_frequency_hz"] = frequency
        output["oscillation_band_power_ratio"] = ratio
        output["oscillation_rms_deg"] = rms
        rise_window = max(1, int(round(rise_smoothing_sec * fps)))
        output["head_tip_vertical_speed_smoothed_norm_s"] = output[
            "head_tip_vertical_speed_norm_s"
        ].rolling(rise_window, center=True, min_periods=rise_window).mean()
        output["rise_candidate"] = (
            output["head_tip_vertical_speed_smoothed_norm_s"] >= rise_velocity_threshold_norm_s
        )
        output["visual_vibrato_candidate"] = (
            (output["oscillation_band_power_ratio"] >= oscillation_min_power_ratio)
            & (output["oscillation_rms_deg"] >= oscillation_min_rms_deg)
        )
        rows.append(output)
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    return result


def _true_runs(frames: np.ndarray, mask: np.ndarray, minimum_frames: int) -> list[tuple[int, int]]:
    runs = []
    start = None
    previous = None
    for index, (frame, active) in enumerate(zip(frames, mask)):
        if active and (start is None or previous is None or frame != previous + 1):
            if start is not None and index - start >= minimum_frames:
                runs.append((start, index - 1))
            start = index
        elif not active and start is not None:
            if index - start >= minimum_frames:
                runs.append((start, index - 1))
            start = None
        previous = frame
    if start is not None and len(frames) - start >= minimum_frames:
        runs.append((start, len(frames) - 1))
    return runs


def instrument_motion_events(
    motion: pd.DataFrame,
    fps: float,
    rise_min_duration_sec: float = .2,
    oscillation_min_duration_sec: float = .3,
    ending_window_sec: float = 5.0,
) -> pd.DataFrame:
    """Consolidate framewise rise and visual-oscillation candidates into events."""
    event_columns = [
        "camera", "instrument", "event_type", "start_frame", "end_frame", "start_sec", "end_sec",
        "duration_sec", "near_end", "peak_upward_speed_norm_s", "dominant_frequency_hz",
        "mean_band_power_ratio", "peak_oscillation_rms_deg",
    ]
    if motion.empty:
        return pd.DataFrame(columns=event_columns)
    rows = []
    definitions = (
        ("instrument_rise", "rise_candidate", max(1, int(round(rise_min_duration_sec * fps)))),
        ("visual_oscillation", "visual_vibrato_candidate",
         max(1, int(round(oscillation_min_duration_sec * fps)))),
    )
    for (camera, instrument), data in motion.groupby(["camera", "instrument"], sort=False):
        data = data.sort_values("frame_idx").reset_index(drop=True)
        last_time = float(data["time_sec"].max())
        for event_type, candidate_column, minimum_frames in definitions:
            mask = data[candidate_column].fillna(False).to_numpy(dtype=bool)
            for start, end in _true_runs(data["frame_idx"].to_numpy(), mask, minimum_frames):
                event = data.iloc[start:end + 1]
                end_sec = float(event["time_sec"].iloc[-1])
                rows.append({
                    "camera": camera, "instrument": instrument, "event_type": event_type,
                    "start_frame": int(event["frame_idx"].iloc[0]),
                    "end_frame": int(event["frame_idx"].iloc[-1]),
                    "start_sec": float(event["time_sec"].iloc[0]), "end_sec": end_sec,
                    "duration_sec": float((event["frame_idx"].iloc[-1] - event["frame_idx"].iloc[0] + 1) / fps),
                    "near_end": bool(last_time - end_sec <= ending_window_sec),
                    "peak_upward_speed_norm_s": float(event["head_tip_vertical_speed_norm_s"].max()),
                    "dominant_frequency_hz": float(event["oscillation_frequency_hz"].median()),
                    "mean_band_power_ratio": float(event["oscillation_band_power_ratio"].mean()),
                    "peak_oscillation_rms_deg": float(event["oscillation_rms_deg"].max()),
                })
    return pd.DataFrame(rows, columns=event_columns)
