from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import librosa
import numpy as np
import pandas as pd
from scipy import ndimage, signal


TORSO_POINTS = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
PERFORMERS = ("guitarist", "bassist")


@dataclass
class PeriodicSynchronyResult:
    signals: pd.DataFrame
    wavelet: pd.DataFrame
    regions: pd.DataFrame
    summary: pd.DataFrame
    metadata: dict[str, Any]


def _smooth_contiguous(frame_idx: np.ndarray, values: np.ndarray, valid: np.ndarray,
                       sigma_frames: float) -> np.ndarray:
    output = np.full(len(values), np.nan, dtype=float)
    start = 0
    while start < len(values):
        if not valid[start]:
            start += 1
            continue
        end = start + 1
        while end < len(values) and valid[end] and frame_idx[end] == frame_idx[end - 1] + 1:
            end += 1
        output[start:end] = ndimage.gaussian_filter1d(
            values[start:end], sigma=max(float(sigma_frames), .01), mode="nearest"
        )
        start = end
    return output


def _signed_sway_from_3d(points_3d: pd.DataFrame, fps: float,
                         config: dict) -> pd.DataFrame:
    if points_3d.empty:
        return pd.DataFrame()
    selected = points_3d[points_3d["keypoint"].isin(TORSO_POINTS)]
    rows: list[dict[str, Any]] = []
    minimum_scale = float(config.get("minimum_body_scale_m", .05))
    sigma_frames = float(config.get("smoothing_sigma_frames", 1.5))
    for performer, data in selected.groupby("performer", sort=False):
        base = data[["frame_idx", "time_sec"]].drop_duplicates("frame_idx").sort_values("frame_idx")
        if base.empty:
            continue
        frames = base["frame_idx"].to_numpy(dtype=int)
        points: dict[str, np.ndarray] = {}
        valid = np.ones(len(base), dtype=bool)
        for name in TORSO_POINTS:
            part = data[data["keypoint"].eq(name)].drop_duplicates("frame_idx").set_index("frame_idx")
            points[name] = np.column_stack([
                base["frame_idx"].map(part[axis]).to_numpy(dtype=float)
                for axis in ("x_m", "y_m", "z_m")
            ])
            valid &= np.isfinite(points[name]).all(axis=1)
        shoulder_mid = (points["left_shoulder"] + points["right_shoulder"]) / 2
        hip_mid = (points["left_hip"] + points["right_hip"]) / 2
        lateral = points["right_shoulder"] - points["left_shoulder"]
        vertical = shoulder_mid - hip_mid
        shoulder_width = np.linalg.norm(lateral, axis=1)
        torso_length = np.linalg.norm(vertical, axis=1)
        body_scale = (shoulder_width + torso_length) / 2
        normals = np.cross(lateral, vertical)
        normal_norm = np.linalg.norm(normals, axis=1)
        valid &= np.isfinite(body_scale) & (body_scale >= minimum_scale)
        valid &= np.isfinite(normal_norm) & (normal_norm > 1e-9)
        normals[valid] /= normal_norm[valid, None]
        reference_forward = np.nanmedian(np.where(valid[:, None], normals, np.nan), axis=0)
        reference_norm = np.linalg.norm(reference_forward)
        if not np.isfinite(reference_norm) or reference_norm <= 1e-9:
            continue
        reference_forward /= reference_norm
        # Anatomical left/right labels fix the normal sign. Flip occasional pose estimates
        # before taking the reference so that a transient keypoint swap cannot cancel it.
        aligned = np.sum(normals * reference_forward, axis=1) >= 0
        normals[~aligned] *= -1
        reference_forward = np.nanmedian(np.where(valid[:, None], normals, np.nan), axis=0)
        reference_forward /= np.linalg.norm(reference_forward)
        center = np.mean(np.stack([points[name] for name in TORSO_POINTS]), axis=0)
        smoothed = np.column_stack([
            _smooth_contiguous(frames, center[:, axis], valid, sigma_frames)
            for axis in range(3)
        ])
        reference_center = np.nanmedian(smoothed, axis=0)
        reference_scale = float(np.nanmedian(body_scale[valid]))
        calibration_method = (
            str(data["calibration_method"].dropna().iloc[0])
            if "calibration_method" in data and data["calibration_method"].notna().any()
            else "calibrated_multiview"
        )
        coordinate_unit = (
            str(data["coordinate_unit"].dropna().iloc[0])
            if "coordinate_unit" in data and data["coordinate_unit"].notna().any()
            else "meter"
        )
        signed = (smoothed - reference_center) @ reference_forward / reference_scale
        signed[~valid] = np.nan
        for index, frame in enumerate(frames):
            rows.append({
                "frame_idx": int(frame), "time_sec": float(base["time_sec"].iloc[index]),
                "performer": performer, "signed_position": signed[index],
                "valid": bool(valid[index]), "signal_source": "triangulated_3d",
                "axis": "anatomical_forward", "unit": "body_scale",
                "reference_scale": reference_scale,
                "axis_x": reference_forward[0], "axis_y": reference_forward[1],
                "axis_z": reference_forward[2],
                "calibration_method": calibration_method,
                "coordinate_unit": coordinate_unit,
            })
    return pd.DataFrame(rows)


def _signed_sway_from_2d(motion: pd.DataFrame, config: dict) -> pd.DataFrame:
    cameras = config.get("cameras", {
        "guitarist": "cam_guitar_close", "bassist": "cam_bass_close",
    })
    fallback_axis = str(config.get("fallback_2d_axis", "depth_proxy"))
    if fallback_axis not in {"depth_proxy", "vertical", "horizontal"}:
        raise ValueError(f"Unsupported periodic synchrony fallback_2d_axis: {fallback_axis}")
    upper = motion[motion["feature"].eq("upper_body")]
    rows: list[dict[str, Any]] = []
    for performer in PERFORMERS:
        camera = cameras[performer]
        data = upper[
            upper["camera"].eq(camera) & upper["performer"].eq(performer)
        ].drop_duplicates("frame_idx").sort_values("frame_idx")
        if data.empty:
            continue
        if "body_scale_reference_px" in data:
            reference_scale = float(np.nanmedian(data["body_scale_reference_px"]))
        else:
            reference_scale = float(np.nanmedian(data["body_scale_px"]))
        if fallback_axis == "depth_proxy":
            scale = data["body_scale_smoothed_px"].to_numpy(dtype=float)
            # Pinhole projection gives apparent scale proportional to 1/depth.
            # Positive values mean motion toward that performer's frontal camera.
            signed = scale / reference_scale - 1.0
            axis = "toward_camera_depth_proxy"
        elif fallback_axis == "vertical":
            y_column = "y_smoothed" if "y_smoothed" in data else "y"
            values = data[y_column].to_numpy(dtype=float)
            signed = -(values - np.nanmedian(values)) / reference_scale
            axis = "image_vertical_up"
        else:
            x_column = "x_smoothed" if "x_smoothed" in data else "x"
            values = data[x_column].to_numpy(dtype=float)
            signed = (values - np.nanmedian(values)) / reference_scale
            axis = "image_horizontal_right"
        valid = np.isfinite(signed)
        if "all_four_keypoints_valid" in data:
            valid &= data["all_four_keypoints_valid"].astype(bool).to_numpy()
        signed[~valid] = np.nan
        for index, row in enumerate(data.itertuples()):
            rows.append({
                "frame_idx": int(row.frame_idx), "time_sec": float(row.time_sec),
                "performer": performer, "signed_position": signed[index],
                "valid": bool(valid[index]), "signal_source": "2d_common_axis_proxy",
                "camera": camera, "axis": axis, "unit": "body_scale",
                "reference_scale": reference_scale,
            })
    return pd.DataFrame(rows)


def build_signed_sway(motion: pd.DataFrame, points_3d: pd.DataFrame, fps: float,
                      config: dict) -> pd.DataFrame:
    requested = str(config.get("coordinate_source", "auto"))
    if requested not in {"auto", "3d", "2d_common_axis"}:
        raise ValueError(f"Unsupported periodic synchrony coordinate_source: {requested}")
    if requested in {"auto", "3d"}:
        result = _signed_sway_from_3d(points_3d, fps, config)
        if set(result.get("performer", pd.Series(dtype=str)).unique()) >= set(PERFORMERS):
            return result
        if requested == "3d":
            raise ValueError(
                "periodic synchrony requested 3d coordinates, but valid calibrated torso tracks "
                "were not available for both performers"
            )
    return _signed_sway_from_2d(motion, config)


def estimate_tempo_bpm(audio: pd.DataFrame, fps: float, config: dict) -> float:
    configured = config.get("tempo_bpm", "auto")
    if configured != "auto":
        tempo = float(configured)
    else:
        if audio.empty or "spectral_flux" not in audio:
            raise ValueError("tempo_bpm=auto requires framewise spectral_flux audio data")
        envelope = audio.sort_values("frame_idx")["spectral_flux"].fillna(0).to_numpy(dtype=float)
        minimum_tempo = float(config.get("tempo_min_bpm", 40.0))
        maximum_tempo = float(config.get("tempo_max_bpm", 240.0))
        tempo_values = librosa.feature.tempo(
            onset_envelope=envelope, sr=fps, hop_length=1, aggregate=np.median,
            start_bpm=float(config.get("tempo_start_bpm", 120.0)), max_tempo=maximum_tempo,
        )
        tempo = float(np.asarray(tempo_values).ravel()[0])
        while tempo < minimum_tempo:
            tempo *= 2.0
        while tempo > maximum_tempo:
            tempo /= 2.0
    if not np.isfinite(tempo) or tempo <= 0:
        raise ValueError(f"Invalid periodic synchrony tempo: {tempo}")
    return tempo


def musical_bands(tempo_bpm: float, config: dict) -> list[dict[str, float | str]]:
    explicit = config.get("bands")
    if explicit:
        bands = []
        for item in explicit:
            low, high = float(item["low_hz"]), float(item["high_hz"])
            if not 0 < low < high:
                raise ValueError(f"Invalid periodic synchrony band: {item}")
            bands.append({"band": str(item["name"]), "low_hz": low, "high_hz": high,
                          "center_hz": float(item.get("center_hz", np.sqrt(low * high)))})
        return bands
    beat_hz = tempo_bpm / 60.0
    beats_per_bar = float(config.get("beats_per_bar", 4.0))
    relative_width = float(config.get("band_relative_half_width", .15))
    return [
        {"band": "bar", "center_hz": beat_hz / beats_per_bar,
         "low_hz": beat_hz / beats_per_bar * (1 - relative_width),
         "high_hz": beat_hz / beats_per_bar * (1 + relative_width)},
        {"band": "beat", "center_hz": beat_hz,
         "low_hz": beat_hz * (1 - relative_width),
         "high_hz": beat_hz * (1 + relative_width)},
    ]


def _aligned_signals(signals: pd.DataFrame, max_gap_frames: int) -> tuple[pd.DataFrame, np.ndarray,
                                                                            np.ndarray, np.ndarray]:
    pivot = signals.pivot_table(
        index=["frame_idx", "time_sec"], columns="performer", values="signed_position",
        aggfunc="first",
    ).reset_index().sort_values("frame_idx")
    if not set(PERFORMERS).issubset(pivot.columns):
        raise ValueError("periodic synchrony requires signed positions for guitarist and bassist")
    full_frames = np.arange(int(pivot.frame_idx.min()), int(pivot.frame_idx.max()) + 1)
    times = pivot.set_index("frame_idx")["time_sec"].reindex(full_frames).interpolate().to_numpy()
    aligned = pd.DataFrame({"frame_idx": full_frames, "time_sec": times})
    valid = np.ones(len(full_frames), dtype=bool)
    arrays = []
    for performer in PERFORMERS:
        raw = pivot.set_index("frame_idx")[performer].reindex(full_frames)
        valid &= raw.notna().to_numpy()
        limited = raw.interpolate(limit=max_gap_frames, limit_area="inside")
        # CWT needs finite input. Longer gaps remain excluded by the scale-dependent mask.
        filled = limited.interpolate(limit_direction="both").ffill().bfill().to_numpy(dtype=float)
        frame_values = full_frames.astype(float)
        fit_valid = raw.notna().to_numpy()
        if fit_valid.sum() >= 2:
            slope, intercept = np.polyfit(frame_values[fit_valid], filled[fit_valid], 1)
            filled = filled - (slope * frame_values + intercept)
        standard_deviation = float(np.nanstd(filled[fit_valid]))
        if not np.isfinite(standard_deviation) or standard_deviation <= 1e-12:
            raise ValueError(f"periodic synchrony {performer} signed position is constant")
        filled /= standard_deviation
        arrays.append(filled)
        aligned[f"{performer}_signed_position"] = raw.to_numpy(dtype=float)
        aligned[f"{performer}_analysis_signal"] = filled
    aligned["pair_valid"] = valid
    return aligned, arrays[0], arrays[1], valid


def _morlet_cwt(values: np.ndarray, fps: float, frequencies: np.ndarray,
                omega0: float) -> tuple[np.ndarray, np.ndarray]:
    scales = omega0 * fps / (2 * np.pi * frequencies)
    coefficients = np.empty((len(scales), len(values)), dtype=np.complex128)
    for index, scale_value in enumerate(scales):
        half_width = max(4, int(np.ceil(4 * scale_value)))
        samples = np.arange(-half_width, half_width + 1, dtype=float)
        wavelet = (
            np.pi ** (-.25)
            * np.exp(1j * omega0 * samples / scale_value)
            * np.exp(-(samples / scale_value) ** 2 / 2)
            / np.sqrt(scale_value)
        )
        coefficients[index] = signal.fftconvolve(
            values, np.conjugate(wavelet[::-1]), mode="same"
        )
    return coefficients, scales


def _smooth_wavelet(values: np.ndarray, scales: np.ndarray,
                    time_smoothing_scale: float, scale_sigma: float) -> np.ndarray:
    output = np.empty_like(values)
    for index, scale_value in enumerate(scales):
        sigma = max(1.0, float(scale_value) * time_smoothing_scale)
        if np.iscomplexobj(values):
            output[index] = (
                ndimage.gaussian_filter1d(values[index].real, sigma=sigma, mode="nearest")
                + 1j * ndimage.gaussian_filter1d(values[index].imag, sigma=sigma, mode="nearest")
            )
        else:
            output[index] = ndimage.gaussian_filter1d(
                values[index], sigma=sigma, mode="nearest"
            )
    if np.iscomplexobj(output):
        return (
            ndimage.gaussian_filter1d(output.real, sigma=scale_sigma, axis=0, mode="nearest")
            + 1j * ndimage.gaussian_filter1d(output.imag, sigma=scale_sigma, axis=0, mode="nearest")
        )
    return ndimage.gaussian_filter1d(output, sigma=scale_sigma, axis=0, mode="nearest")


def _wavelet_coherence(wx: np.ndarray, wy: np.ndarray, scales: np.ndarray,
                       config: dict) -> tuple[np.ndarray, np.ndarray]:
    inverse_scale = 1.0 / scales[:, None]
    time_factor = float(config.get("time_smoothing_scale", .5))
    scale_sigma = float(config.get("scale_smoothing_bins", 1.0))
    cross = _smooth_wavelet(wx * np.conjugate(wy) * inverse_scale, scales,
                            time_factor, scale_sigma)
    power_x = _smooth_wavelet(np.abs(wx) ** 2 * inverse_scale, scales,
                              time_factor, scale_sigma)
    power_y = _smooth_wavelet(np.abs(wy) ** 2 * inverse_scale, scales,
                              time_factor, scale_sigma)
    denominator = np.maximum(power_x * power_y, 1e-15)
    coherence = np.clip(np.abs(cross) ** 2 / denominator, 0.0, 1.0)
    return coherence.real, np.angle(cross)


def _valid_wavelet_mask(pair_valid: np.ndarray, scales: np.ndarray) -> np.ndarray:
    n = len(pair_valid)
    edge_distance = np.minimum(np.arange(n) + 1, np.arange(n, 0, -1)).astype(float)
    if pair_valid.all():
        gap_distance = np.full(n, np.inf)
    else:
        gap_distance = ndimage.distance_transform_edt(pair_valid)
    usable_distance = np.minimum(edge_distance, gap_distance)
    return usable_distance[None, :] >= np.sqrt(2.0) * scales[:, None]


def _band_mask(frequencies: np.ndarray, bands: list[dict[str, Any]]) -> tuple[np.ndarray, list[str]]:
    names = np.full(len(frequencies), "", dtype=object)
    selected = np.zeros(len(frequencies), dtype=bool)
    for band in bands:
        inside = (frequencies >= band["low_hz"]) & (frequencies <= band["high_hz"])
        names[inside] = str(band["band"])
        selected |= inside
    return selected, names.tolist()


def _cluster_masses(values: np.ndarray, threshold: np.ndarray,
                    mask: np.ndarray) -> tuple[np.ndarray, int, list[float]]:
    candidates = mask & np.isfinite(values) & np.isfinite(threshold) & (values > threshold)
    labels, count = ndimage.label(candidates, structure=np.ones((3, 3), dtype=int))
    masses = [float(np.sum((values - threshold)[labels == label])) for label in range(1, count + 1)]
    return labels, count, masses


def _surrogate_cluster_test(
    wx: np.ndarray,
    wy: np.ndarray,
    pair_valid: np.ndarray,
    scales: np.ndarray,
    frequencies: np.ndarray,
    bands: list[dict[str, Any]],
    fps: float,
    config: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    coherence, phase = _wavelet_coherence(wx, wy, scales, config)
    valid_mask = _valid_wavelet_mask(pair_valid, scales)
    selected_frequency, band_names = _band_mask(frequencies, bands)
    inference_mask = valid_mask & selected_frequency[:, None]
    surrogate_count = int(config.get("surrogate_count", 200))
    if surrogate_count < 20:
        raise ValueError("periodic synchrony surrogate_count must be at least 20")
    minimum_shift = max(1, int(round(float(config.get("minimum_shift_sec", 5.0)) * fps)))
    available_shifts = np.arange(minimum_shift, len(pair_valid) - minimum_shift + 1)
    if not len(available_shifts):
        raise ValueError("periodic synchrony recording is too short for the configured surrogate shift")
    rng = np.random.default_rng(int(config.get("random_seed", 20261007)))
    replace = surrogate_count > len(available_shifts)
    shifts = rng.choice(available_shifts, surrogate_count, replace=replace)
    surrogate_values = np.full((surrogate_count,) + coherence.shape, np.nan, dtype=np.float32)
    surrogate_masks = np.zeros((surrogate_count,) + coherence.shape, dtype=bool)
    for index, shift in enumerate(shifts):
        shifted_wy = np.roll(wy, int(shift), axis=1)
        shifted_valid = pair_valid & np.roll(pair_valid, int(shift))
        shifted_valid[int(shift) % len(shifted_valid)] = False
        shifted_coherence, _ = _wavelet_coherence(wx, shifted_wy, scales, config)
        shifted_mask = _valid_wavelet_mask(shifted_valid, scales) & selected_frequency[:, None]
        surrogate_values[index] = np.where(shifted_mask, shifted_coherence, np.nan)
        surrogate_masks[index] = shifted_mask
    point_alpha = float(config.get("pointwise_alpha", .05))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        threshold = np.nanquantile(surrogate_values, 1.0 - point_alpha, axis=0)
    labels, count, masses = _cluster_masses(coherence, threshold, inference_mask)
    null_max_masses = np.zeros(surrogate_count, dtype=float)
    for index in range(surrogate_count):
        _, _, null_masses = _cluster_masses(
            surrogate_values[index], threshold, surrogate_masks[index]
        )
        null_max_masses[index] = max(null_masses, default=0.0)
    cluster_alpha = float(config.get("cluster_alpha", .05))
    significant = np.zeros_like(inference_mask)
    regions: list[dict[str, Any]] = []
    for label in range(1, count + 1):
        cluster = labels == label
        mass = masses[label - 1]
        p_value = float((1 + np.sum(null_max_masses >= mass)) / (surrogate_count + 1))
        is_significant = p_value <= cluster_alpha
        if is_significant:
            significant |= cluster
        frequency_indices, time_indices = np.where(cluster)
        region_bands = sorted({band_names[index] for index in frequency_indices if band_names[index]})
        regions.append({
            "cluster_id": label, "cluster_mass": mass, "cluster_p_value": p_value,
            "significant": is_significant, "band": "+".join(region_bands),
            "frequency_index_min": int(frequency_indices.min()),
            "frequency_index_max": int(frequency_indices.max()),
            "time_index_min": int(time_indices.min()), "time_index_max": int(time_indices.max()),
        })
    return coherence, phase, significant, labels, regions


def _segments(config: dict, start_time: float, end_time: float) -> list[dict[str, Any]]:
    configured = config.get("segments")
    if not configured:
        return [{"label": "full", "start_sec": start_time, "end_sec": end_time}]
    segments = []
    for item in configured:
        if isinstance(item, dict):
            start, end = float(item["start_sec"]), float(item["end_sec"])
            label = str(item.get("label", f"{start:g}-{end:g}s"))
        else:
            start, end = map(float, item)
            label = f"{start:g}-{end:g}s"
        if end > start and end > start_time and start < end_time:
            segments.append({"label": label, "start_sec": max(start, start_time),
                             "end_sec": min(end, end_time)})
    return segments or [{"label": "full", "start_sec": start_time, "end_sec": end_time}]


def _circular_statistics(phases: np.ndarray) -> tuple[float, float]:
    if not len(phases):
        return np.nan, np.nan
    vector = np.mean(np.exp(1j * phases))
    return float(np.degrees(np.angle(vector))), float(np.abs(vector))


def analyze_periodic_synchrony(
    motion: pd.DataFrame,
    points_3d: pd.DataFrame,
    audio: pd.DataFrame,
    fps: float,
    config: dict | None = None,
) -> PeriodicSynchronyResult:
    config = config or {}
    signals = build_signed_sway(motion, points_3d, fps, config)
    aligned, guitar, bass, pair_valid = _aligned_signals(
        signals, int(config.get("max_interpolation_gap_frames", 3))
    )
    tempo_bpm = estimate_tempo_bpm(audio, fps, config)
    bands = musical_bands(tempo_bpm, config)
    minimum_frequency = float(config.get("minimum_frequency_hz", .25))
    maximum_frequency = float(config.get("maximum_frequency_hz", 4.0))
    frequency_count = int(config.get("frequency_count", 48))
    frequencies = np.geomspace(minimum_frequency, maximum_frequency, frequency_count)
    omega0 = float(config.get("morlet_omega0", 6.0))
    wx, scales = _morlet_cwt(guitar, fps, frequencies, omega0)
    wy, _ = _morlet_cwt(bass, fps, frequencies, omega0)
    coherence, phase, significant, cluster_labels, region_rows = _surrogate_cluster_test(
        wx, wy, pair_valid, scales, frequencies, bands, fps, config
    )
    valid_mask = _valid_wavelet_mask(pair_valid, scales)
    selected_frequency, band_names = _band_mask(frequencies, bands)
    records: list[dict[str, Any]] = []
    for frequency_index, frequency in enumerate(frequencies):
        if not selected_frequency[frequency_index]:
            continue
        for time_index, row in enumerate(aligned.itertuples()):
            if not valid_mask[frequency_index, time_index]:
                continue
            records.append({
                "frame_idx": int(row.frame_idx), "time_sec": float(row.time_sec),
                "frequency_hz": float(frequency), "period_sec": float(1 / frequency),
                "band": band_names[frequency_index],
                "coherence": float(coherence[frequency_index, time_index]),
                "relative_phase_rad": float(phase[frequency_index, time_index]),
                "relative_phase_deg": float(np.degrees(phase[frequency_index, time_index])),
                "phase_convention": "guitarist_minus_bassist; positive means bassist follows",
                "significant": bool(significant[frequency_index, time_index]),
                "significant_cluster_id": (
                    int(cluster_labels[frequency_index, time_index])
                    if significant[frequency_index, time_index] else 0
                ),
            })
    wavelet = pd.DataFrame(records)
    if wavelet.empty:
        raise ValueError(
            "periodic synchrony has no valid time-frequency points after gap and "
            "cone-of-influence masking; inspect 3D torso keypoint continuity"
        )
    regions = []
    for region in region_rows:
        f0, f1 = region.pop("frequency_index_min"), region.pop("frequency_index_max")
        t0, t1 = region.pop("time_index_min"), region.pop("time_index_max")
        cluster_id = int(region["cluster_id"])
        cluster_mask = cluster_labels == cluster_id
        cluster_phase = phase[cluster_mask] if region["significant"] else np.array([])
        mean_phase, plv = _circular_statistics(cluster_phase)
        regions.append(region | {
            "start_sec": float(aligned.time_sec.iloc[t0]), "end_sec": float(aligned.time_sec.iloc[t1]),
            "low_hz": float(frequencies[f0]), "high_hz": float(frequencies[f1]),
            "peak_coherence": float(np.nanmax(coherence[cluster_mask])),
            "mean_coherence": float(np.nanmean(coherence[cluster_mask])),
            "mean_relative_phase_deg": mean_phase, "plv": plv,
            "n_significant_points": int(cluster_mask.sum()) if region["significant"] else 0,
        })
    regions_table = pd.DataFrame(regions)
    summary_rows = []
    for segment_item in _segments(config, float(aligned.time_sec.min()), float(aligned.time_sec.max())):
        for band in bands:
            selected = wavelet[
                wavelet["band"].eq(band["band"])
                & wavelet["time_sec"].ge(segment_item["start_sec"])
                & wavelet["time_sec"].lt(segment_item["end_sec"])
            ]
            significant_rows = selected[selected["significant"]]
            mean_phase, plv = _circular_statistics(
                significant_rows["relative_phase_rad"].to_numpy(dtype=float)
            )
            delay = (
                np.radians(mean_phase) / (2 * np.pi * float(band["center_hz"]))
                if np.isfinite(mean_phase) else np.nan
            )
            summary_rows.append({
                "segment": segment_item["label"], "start_sec": segment_item["start_sec"],
                "end_sec": segment_item["end_sec"], "band": band["band"],
                "band_low_hz": band["low_hz"], "band_center_hz": band["center_hz"],
                "band_high_hz": band["high_hz"], "n_valid_time_frequency_points": len(selected),
                "n_significant_points": len(significant_rows),
                "significant_fraction": len(significant_rows) / len(selected) if len(selected) else np.nan,
                "mean_significant_coherence": significant_rows["coherence"].mean(),
                "mean_relative_phase_deg": mean_phase, "phase_locking_value": plv,
                "equivalent_delay_sec": delay,
                "phase_convention": "positive delay means bassist follows guitarist",
            })
    summary = pd.DataFrame(summary_rows)
    signal_source = str(signals["signal_source"].iloc[0])
    calibration_method = (
        str(signals["calibration_method"].dropna().iloc[0])
        if "calibration_method" in signals and signals["calibration_method"].notna().any()
        else None
    )
    metadata = {
        "tempo_bpm": tempo_bpm, "fps": fps, "signal_source": signal_source,
        "axis": str(signals["axis"].iloc[0]), "surrogate_method": "circular_time_shift",
        "surrogate_count": int(config.get("surrogate_count", 200)),
        "pointwise_alpha": float(config.get("pointwise_alpha", .05)),
        "cluster_alpha": float(config.get("cluster_alpha", .05)),
        "phase_convention": "guitarist_minus_bassist; positive means bassist follows",
        "calibration_method": calibration_method,
        "scientific_warning": (
            "2D torso-scale depth is a signed perspective proxy, not metric anterior-posterior position; "
            "calibrated 3D is required for physical forward displacement."
            if signal_source == "2d_common_axis_proxy" and signals["axis"].iloc[0] == "toward_camera_depth_proxy"
            else (
                "3D was reconstructed by post-hoc static-background self-calibration. Camera intrinsics, "
                "zero lens distortion, and translation scale are estimated assumptions; interpret results "
                "with reprojection and sensitivity diagnostics, not as marker-calibrated metric 3D."
                if calibration_method == "posthoc_static_background_self_calibration" else None
            )
        ),
    }
    signals = signals.merge(aligned, on=["frame_idx", "time_sec"], how="left")
    return PeriodicSynchronyResult(signals, wavelet, regions_table, summary, metadata)
