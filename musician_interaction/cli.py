from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import cv2

from .calibration import calibrate_charuco, calibration_image_sets
from .config import load_config
from .face import build_face_estimator
from .head_direction import write_head_direction_report
from .laeo import fuse_close_reference_scores
from .outputs import save_periodic_synchrony_graphs, write_manifest, write_table
from .periodic_synchrony import analyze_periodic_synchrony
from .pipeline import inspect_inputs, run_pipeline
from .posthoc_calibration import estimate_posthoc_calibration
from .qc import reprojection_quality
from .triangulation import triangulate_table
from .video import FPS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synchronized musician interaction analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        item = sub.add_parser(name)
        item.add_argument("--config", default="configs/mvp.yaml")
        if name == "run":
            item.add_argument(
                "--start-seconds", type=float, default=0.0,
                help="video time in seconds at which analysis starts (default: 0)",
            )
            item.add_argument("--max-seconds", type=float)
            item.add_argument("--max-frames", type=int)
    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--config", default="configs/mvp.yaml")
    face_check = sub.add_parser("face-check")
    face_check.add_argument("--config", default="configs/mvp.yaml")
    face_check.add_argument("--image", required=True)
    triangulate = sub.add_parser("triangulate")
    triangulate.add_argument("--config", default="configs/mvp.yaml")
    triangulate.add_argument("--keypoints", required=True)
    triangulate.add_argument("--output", required=True)
    head_summary = sub.add_parser("head-summary")
    head_summary.add_argument("--config", default="configs/mvp.yaml")
    head_summary.add_argument("--input", default="out/mvp/tables/head_pose_gaze.csv")
    head_summary.add_argument("--output-dir", default="output/tables")
    head_summary.add_argument("--camera", default="cam_wide")
    laeo_fuse = sub.add_parser("laeo-fuse")
    laeo_fuse.add_argument("--config", default="configs/mvp.yaml")
    laeo_fuse.add_argument("--input")
    laeo_fuse.add_argument("--heads")
    laeo_fuse.add_argument("--output")
    periodic = sub.add_parser("periodic-synchrony")
    periodic.add_argument("--config", default="configs/mvp.yaml")
    periodic.add_argument("--tables-dir")
    periodic.add_argument("--output-dir")
    periodic.add_argument("--surrogates", type=int)
    posthoc = sub.add_parser(
        "posthoc-3d",
        help="reconstruct 3D from synchronized videos using static-background self-calibration",
    )
    posthoc.add_argument("--config", default="configs/mvp.yaml")
    posthoc.add_argument("--keypoints")
    posthoc.add_argument("--tables-dir")
    posthoc.add_argument("--output-dir")
    posthoc.add_argument("--calibration-output")
    posthoc.add_argument("--surrogates", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.command == "validate":
        print(json.dumps(inspect_inputs(config), ensure_ascii=False, indent=2))
    elif args.command == "run":
        print(json.dumps(
            run_pipeline(
                config, max_seconds=args.max_seconds, max_frames=args.max_frames,
                start_seconds=args.start_seconds,
            ),
            ensure_ascii=False, indent=2,
        ))
    elif args.command == "calibrate":
        section = config.data["calibration"]
        cameras = list(config.data["video"]["cameras"])
        images = calibration_image_sets(config.resolve(section["images_directory"]), cameras,
                                        section.get("image_glob", "*.png"))
        result = calibrate_charuco(images, section["charuco"], config.resolve(section["output_file"]))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "face-check":
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        estimator = build_face_estimator(config.data["face"], config.resolve)
        try:
            faces = estimator.infer(frame)
            print(json.dumps([{
                "yaw_deg": item.yaw,
                "pitch_deg": item.pitch,
                "roll_deg": item.roll,
                "head_position_3d": item.position_3d.tolist(),
                "gaze_direction_3d": item.gaze_direction_3d.tolist(),
            } for item in faces], indent=2))
        finally:
            estimator.close()
    elif args.command == "triangulate":
        section = config.data["calibration"]
        keypoints = pd.read_csv(args.keypoints)
        points, errors = triangulate_table(keypoints, config.resolve(section["output_file"]),
                                           float(config.data["pose"].get("keypoint_score_threshold", .3)))
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        points.to_csv(output, index=False)
        errors.to_csv(output.with_name(output.stem + "_reprojection.csv"), index=False)
    elif args.command == "posthoc-3d":
        source_root = config.resolve(config.data["output"]["directory"])
        source_tables = config.resolve(args.tables_dir) if args.tables_dir else source_root / "tables"
        posthoc_config = dict(config.data.get("posthoc_calibration", {}))
        output_root = (
            config.resolve(args.output_dir) if args.output_dir
            else config.resolve(posthoc_config.get(
                "output_directory", str(Path(config.data["output"]["directory"]) / "posthoc_3d")
            ))
        )
        keypoints_path = (
            config.resolve(args.keypoints) if args.keypoints
            else source_tables / "pose_keypoints_2d.csv"
        )
        calibration_path = (
            config.resolve(args.calibration_output) if args.calibration_output
            else output_root / "calibration" / "posthoc_calibration.json"
        )
        keypoints = pd.read_csv(keypoints_path, low_memory=False)
        camera_paths = {
            camera: config.resolve(item["path"])
            for camera, item in config.data["video"]["cameras"].items()
        }
        posthoc_config.setdefault(
            "keypoint_score_threshold",
            float(config.data["pose"].get("keypoint_score_threshold", .3)),
        )
        calibration_result = estimate_posthoc_calibration(
            camera_paths, keypoints, float(FPS), posthoc_config, calibration_path
        )
        quality_config = posthoc_config.get("triangulation_quality", {})
        selected_keypoints = posthoc_config.get("triangulation_keypoints")
        triangulation_input = (
            keypoints[keypoints["keypoint"].isin(selected_keypoints)]
            if selected_keypoints else keypoints
        )
        points, errors = triangulate_table(
            triangulation_input, calibration_path,
            float(config.data["pose"].get("keypoint_score_threshold", .3)),
            quality_config,
        )
        if points.empty:
            raise ValueError(
                "Post-hoc calibration completed, but no 3D keypoints passed triangulation quality checks"
            )
        errors = reprojection_quality(
            errors, float(config.data.get("qc", {}).get("reprojection_warn_px", 5.0))
        )
        parquet = bool(config.data["output"].get("parquet", True))
        write_table(calibration_result.matches, output_root / "tables" / "posthoc_background_matches", parquet)
        write_table(calibration_result.pairs, output_root / "tables" / "posthoc_calibration_pairs", parquet)
        write_table(points, output_root / "tables" / "keypoints_3d", parquet)
        write_table(errors, output_root / "tables" / "qc_reprojection", parquet)

        motion = pd.read_csv(source_tables / "motion_features.csv", low_memory=False)
        audio = pd.read_csv(source_tables / "audio_features.csv")
        periodic_config = dict(config.data.get("analysis", {}).get("periodic_synchrony", {}))
        periodic_config["coordinate_source"] = "3d"
        if args.surrogates is not None:
            periodic_config["surrogate_count"] = args.surrogates
        periodic_result = analyze_periodic_synchrony(
            motion, points, audio, float(FPS), periodic_config
        )
        for name, table in {
            "periodic_synchrony_signal": periodic_result.signals,
            "wavelet_coherence": periodic_result.wavelet,
            "wavelet_significant_regions": periodic_result.regions,
            "periodic_synchrony_summary": periodic_result.summary,
        }.items():
            write_table(table, output_root / "tables" / name, parquet)
        save_periodic_synchrony_graphs(
            periodic_result.signals, periodic_result.wavelet, periodic_result.summary,
            periodic_result.metadata, output_root / "graphs",
        )
        accepted_groups = errors[
            errors.get("accepted", pd.Series(False, index=errors.index)).astype(bool)
        ]
        manifest = {
            "status": "completed",
            "method": calibration_result.calibration["method"],
            "scientific_warning": periodic_result.metadata.get("scientific_warning"),
            "source_keypoints": str(keypoints_path),
            "source_tables": str(source_tables),
            "calibration_file": str(calibration_path),
            "shared_focal_length_px": calibration_result.calibration["shared_focal_length_px"],
            "horizontal_fov_deg": calibration_result.calibration["horizontal_fov_deg"],
            "translation_scale_method": calibration_result.calibration["translation_scale_method"],
            "keypoints_3d": len(points),
            "accepted_reprojection_rows": len(accepted_groups),
            "rejected_reprojection_rows": int((~errors["accepted"].astype(bool)).sum()),
            "periodic_synchrony": periodic_result.metadata,
        }
        write_manifest(output_root / "manifest.json", manifest)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    elif args.command == "head-summary":
        heads = pd.read_csv(config.resolve(args.input))
        result = write_head_direction_report(
            heads, config.resolve(args.output_dir), args.camera,
            gaze_config=config.data.get("gaze", {}),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "laeo-fuse":
        tables = config.resolve(config.data["output"]["directory"]) / "tables"
        input_path = config.resolve(args.input) if args.input else tables / "laeo_by_time.csv"
        heads_path = config.resolve(args.heads) if args.heads else tables / "head_pose_gaze.csv"
        output_path = config.resolve(args.output) if args.output else tables / "laeo_by_time"
        output_base = output_path.with_suffix("") if output_path.suffix else output_path
        fused = fuse_close_reference_scores(
            pd.read_csv(input_path), pd.read_csv(heads_path), config.data.get("laeo", {})
        )
        paths = write_table(fused, output_base, bool(config.data["output"].get("parquet", True)))
        summary = {
            "rows": len(fused),
            "valid_scores": int(fused["laeo_score"].notna().sum()),
            "interpolated_scores": int(fused["laeo_score_was_interpolated"].sum()),
            "smoothing_input_valid_scores": int(fused["laeo_score_interpolated"].notna().sum()),
            "files": [str(path) for path in paths],
            "source_A": fused["p_A_source"].value_counts().to_dict(),
            "source_B": fused["p_B_source"].value_counts().to_dict(),
        }
        manifest_path = tables.parent / "manifest.json"
        if args.output is None and manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["laeo"] = {
                **config.data.get("laeo", {}),
                "rows": summary["rows"],
                "valid_scores": summary["valid_scores"],
                "interpolated_scores": summary["interpolated_scores"],
                "smoothing_input_valid_scores": summary["smoothing_input_valid_scores"],
                "source_A": summary["source_A"],
                "source_B": summary["source_B"],
            }
            write_manifest(manifest_path, manifest)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == "periodic-synchrony":
        output_root = (
            config.resolve(args.output_dir) if args.output_dir
            else config.resolve(config.data["output"]["directory"])
        )
        tables = config.resolve(args.tables_dir) if args.tables_dir else output_root / "tables"
        motion = pd.read_csv(tables / "motion_features.csv", low_memory=False)
        audio = pd.read_csv(tables / "audio_features.csv")
        points_path = tables / "keypoints_3d.csv"
        points_3d = pd.read_csv(points_path) if points_path.exists() else pd.DataFrame()
        periodic_config = dict(config.data.get("analysis", {}).get("periodic_synchrony", {}))
        if args.surrogates is not None:
            periodic_config["surrogate_count"] = args.surrogates
        result = analyze_periodic_synchrony(
            motion, points_3d, audio, float(FPS), periodic_config
        )
        parquet = bool(config.data["output"].get("parquet", True))
        for name, table in {
            "periodic_synchrony_signal": result.signals,
            "wavelet_coherence": result.wavelet,
            "wavelet_significant_regions": result.regions,
            "periodic_synchrony_summary": result.summary,
        }.items():
            write_table(table, output_root / "tables" / name, parquet)
        save_periodic_synchrony_graphs(
            result.signals, result.wavelet, result.summary, result.metadata,
            output_root / "graphs",
        )
        manifest_path = output_root / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["periodic_synchrony"] = result.metadata
            write_manifest(manifest_path, manifest)
        print(json.dumps(result.metadata | {
            "summary_rows": len(result.summary), "significant_regions": (
                int(result.regions["significant"].sum()) if not result.regions.empty else 0
            ),
        }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
