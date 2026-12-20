"""Prepare videos and run the upper-body Pearson pipeline for each one."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm"}


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("正の有限値を指定してください")
    return number


def nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("0以上の有限値を指定してください")
    return number


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("1以上の整数を指定してください")
    return number


def analysis_interval(duration: float, start: float = 0., max_seconds: float | None = None,
                      end: float | None = None, trim_end: float | None = None,
                      full: bool = False) -> tuple[float, float]:
    """Select [start,end) in original-video seconds; default is 60 seconds."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("動画の長さを取得できません")
    if not math.isfinite(start) or start < 0 or start >= duration:
        raise ValueError("開始時刻は0以上、動画の長さ未満にしてください")
    if end is None:
        if trim_end is not None:
            end = duration - trim_end
        elif full:
            end = duration
        else:
            end = min(duration, start + (60. if max_seconds is None else max_seconds))
    if not math.isfinite(end) or end <= start or end > duration:
        raise ValueError("終了時刻は開始時刻より後、動画の長さ以下にしてください")
    return start, end


def roi(value: str) -> tuple[int, int, int, int]:
    try:
        x, y, width, height = map(int, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROIは x,y,width,height で指定してください") from exc
    if x < 0 or y < 0 or width < 2 or height < 2:
        raise argparse.ArgumentTypeError("ROIの座標は0以上、幅・高さは2以上が必要です")
    return x, y, width, height


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="動画ごとに初期領域JSON、上半身の姿勢推定・正規化速度・Pearson相互相関を出力",
    )
    result.add_argument("videos", type=Path, nargs="+", metavar="VIDEO_OR_DIR",
                        help="動画を1本以上、または動画を再帰的に探すディレクトリ")
    result.add_argument("--output-dir", type=Path, help="出力先（複数動画では動画別ディレクトリの親）")
    result.add_argument("--start-seconds", type=nonnegative_float, default=0., help="元動画内の解析開始時刻（秒、既定0）")
    duration = result.add_mutually_exclusive_group()
    duration.add_argument("--max-seconds", type=positive_float, help="開始時刻からの解析秒数（未指定時60秒）")
    duration.add_argument("--full", action="store_true", help="開始時刻から動画の最後まで解析")
    duration.add_argument("--end-seconds", type=positive_float, help="元動画内の解析終了時刻（秒、この時刻を含まない）")
    duration.add_argument("--trim-end-seconds", type=nonnegative_float, help="末尾から除外する秒数（例14で末尾14秒を除外）")
    result.add_argument("--left", choices=("bassist", "guitarist"),
                        help="従来の2人モードを使用し、画面左の担当を指定（右はもう一方）")
    result.add_argument("--device", default="auto", help="auto / cpu / cuda:0 など（既定auto）")
    result.add_argument("--max-lag-seconds", type=positive_float, default=2.0, help="最大時間差（既定±2秒）")
    result.add_argument("--max-width", type=int, default=1920, help="解析用動画の最大幅（既定1920）")
    result.add_argument("--guitar-roi", type=roi, help="元動画上のギター奏者の領域 x,y,width,height")
    result.add_argument("--bass-roi", type=roi, help="元動画上のベース奏者の領域 x,y,width,height")
    result.add_argument("--no-overlay", action="store_true", help="姿勢確認用の重畳動画を出力しない")
    result.add_argument("--performers", nargs="+", help="追跡する担当ID。初期状態の左から右の順で指定（例 bassist vocalist drummer guitarist）")
    result.add_argument("--identity-file", type=Path, help="既存の人物領域JSON。省略時は自動作成（担当IDはJSONからも読込可能）")
    result.add_argument("--num-performers", type=positive_int, help="検出する人数を指定（省略時は複数フレームから推定）")
    result.add_argument("--identity-scan-samples", type=positive_int, default=32,
                        help="初期人物検出で調べるフレーム数（既定32、2以上）")
    result.add_argument("--instrument-roles", action="store_true",
                        help="複数フレームの人物と楽器の位置関係から担当を推定")
    result.add_argument("--instrument-model", help="OWLv2モデルIDまたはローカルディレクトリ")
    result.add_argument("--identities-only", action="store_true",
                        help="自動初期領域JSONと確認画像の生成まで実行")
    result.add_argument("--heatmap-window-seconds", type=positive_float, default=5., help="ヒートマップの相関窓幅（秒、既定5）")
    result.add_argument("--heatmap-hop-seconds", type=positive_float, default=.2, help="ヒートマップの窓移動幅（秒、既定0.2）")
    return result


def video_inputs(paths: list[Path]) -> list[Path]:
    videos = []
    for path in paths:
        path = path.expanduser().resolve()
        if path.is_dir():
            found = sorted(item for item in path.rglob("*") if item.is_file()
                           and item.suffix.lower() in VIDEO_SUFFIXES
                           and not any(part.startswith(".") for part in item.relative_to(path).parts))
            if not found:
                raise ValueError(f"対応する動画がありません: {path}")
            videos.extend(found)
        else:
            videos.append(path)
    return list(dict.fromkeys(path.resolve() for path in videos))


def main() -> None:
    arguments = parser()
    args = arguments.parse_args()
    try:
        sources = video_inputs(args.videos)
    except ValueError as exc:
        arguments.error(str(exc))
    batch = len(sources) > 1 or any(path.expanduser().is_dir() for path in args.videos)
    if not batch:
        try:
            analyze_video(args, sources[0])
        except ValueError as exc:
            arguments.error(str(exc))
        return
    if args.identity_file:
        arguments.error("動画ごとの初期領域を使うため、複数動画に共通の --identity-file は指定できません")
    if args.output_dir:
        root = args.output_dir.expanduser().resolve()
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            arguments.error("出力先には新しいディレクトリまたは空のディレクトリを指定してください")
        root.mkdir(parents=True, exist_ok=True)
    else:
        parent = REPO / "out" / "upper_body"
        parent.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="batch_", dir=parent))
    summary = []
    report = root / "batch_summary.json"
    for index, source in enumerate(sources, 1):
        output = root / f"{index:03d}_{source.stem}"
        options = argparse.Namespace(**vars(args))
        options.output_dir = output
        print(f"[{index}/{len(sources)}] {source}", flush=True)
        item = {"source": str(source), "output_dir": str(output), "status": "ok"}
        try:
            analyze_video(options, source)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            item.update(status="failed", error=str(exc))
            print(f"解析失敗: {source.name} ({exc})", file=sys.stderr, flush=True)
        summary.append(item)
        pending = report.with_suffix(".tmp")
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pending.replace(report)
    failed = sum(item["status"] == "failed" for item in summary)
    print(f"一括解析: 成功 {len(summary) - failed} / 失敗 {failed}\n結果: {report}", flush=True)
    if failed:
        raise SystemExit(1)


def analyze_video(args: argparse.Namespace, source: Path) -> None:
    if not source.is_file():
        raise ValueError(f"動画が見つかりません: {source}")
    if args.max_width < 2:
        raise ValueError("--max-width は2以上が必要です")
    if round(args.heatmap_window_seconds * 30000 / 1001) < 20 or round(args.heatmap_hop_seconds * 30000 / 1001) < 1:
        raise ValueError("ヒートマップの窓幅は20フレーム以上、移動幅は1フレーム以上が必要です")
    if (args.guitar_roi is None) != (args.bass_roi is None):
        raise ValueError("--guitar-roi と --bass-roi は両方指定してください")
    if args.identity_scan_samples < 2:
        raise ValueError("--identity-scan-samples は2以上が必要です")
    if args.performers and len(set(args.performers)) != len(args.performers):
        raise ValueError("--performers のIDは重複しないようにしてください")
    if args.performers and args.guitar_roi:
        raise ValueError("--performers と固定切り抜きROIは併用できません")
    if (args.left or args.guitar_roi) and (args.identity_file or args.num_performers):
        raise ValueError("従来の2人モードと --identity-file / --num-performers は併用できません")
    if args.left and args.performers:
        raise ValueError("--left と --performers は併用できません")
    if args.instrument_model and not args.instrument_roles:
        raise ValueError("--instrument-model には --instrument-roles を指定してください")
    if (args.identities_only or args.instrument_roles) and (args.identity_file or args.left or args.guitar_roi):
        raise ValueError("--identities-only / --instrument-roles は自動初期領域の生成時に指定してください")
    if args.instrument_roles and args.performers:
        raise ValueError("担当を自動で推定する場合、--performers は指定できません")
    anchors = []
    if args.identity_file:
        try:
            identity_data = json.loads(args.identity_file.expanduser().read_text(encoding="utf-8"))
            if not args.performers:
                args.performers = identity_data.get("performers") or list(identity_data["anchors"][0]["regions"])
            if not args.performers or len(set(args.performers)) != len(args.performers):
                raise ValueError("JSONの担当IDは空でなく、重複しない必要があります")
            previous_time = -1.
            for event in identity_data["anchors"]:
                time = float(event["time_sec"])
                if not math.isfinite(time) or time < 0 or time <= previous_time:
                    raise ValueError("anchor時刻は0以上、昇順で指定してください")
                previous_time = time
                regions = event["regions"]
                if not regions or not set(regions).issubset(args.performers):
                    raise ValueError("regionsには --performers の担当IDを指定してください")
                for role, region in regions.items():
                    x, y, w, h = map(float, region)
                    if not all(math.isfinite(v) for v in (x, y, w, h)) or min(x, y) < 0 or min(w, h) <= 0 or x + w > 1 or y + h > 1:
                        raise ValueError("領域は0〜1の x,y,width,height で動画内に指定してください")
                    regions[role] = [x, y, w, h]
                frame_idx = event.get("frame_idx", int(math.ceil(time * 30000 / 1001)))
                if not isinstance(frame_idx, int) or frame_idx < 0 or abs(frame_idx * 1001 / 30000 - time) > 1001 / 30000:
                    raise ValueError("frame_idx と time_sec が一致しません")
                anchors.append({"frame_idx": frame_idx, "regions": regions})
            if not anchors or set(anchors[0]["regions"]) != set(args.performers):
                raise ValueError("最初のanchorでは全員の領域を指定してください")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"identity-fileを読み込めません: {exc}") from exc
    if args.performers and args.num_performers is not None and len(args.performers) != args.num_performers:
        raise ValueError("--num-performers と担当IDの人数が一致しません")
    for command in ("ffmpeg", "ffprobe"):
        if not shutil.which(command):
            raise ValueError(f"{command} が必要です")

    # Check the actual inference dependencies before transcoding a potentially long video.
    import torch
    from mmpose.apis import MMPoseInferencer  # noqa: F401
    from musician_interaction.pose import build_pose_estimator
    from musician_interaction.identity_discovery import discover_identities

    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDAを利用できません。--device cpu を指定してください")

    instrument_detector = None
    if args.instrument_roles:
        from musician_interaction.instrument_roles import DEFAULT_MODEL, load_instrument_detector
        try:
            instrument_detector = load_instrument_detector(args.instrument_model or DEFAULT_MODEL, device)
        except ImportError as exc:
            raise ImportError("楽器推定には requirements-instrument-roles.txt の依存関係が必要です") from exc

    probe = subprocess.run([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source),
    ], check=True, capture_output=True, text=True)
    probe_data = json.loads(probe.stdout)
    streams = probe_data["streams"]
    video = next((stream for stream in streams if stream["codec_type"] == "video"), None)
    if video is None:
        raise ValueError("映像トラックがありません")
    duration = float(video.get("duration", probe_data.get("format", {}).get("duration", "nan")))
    start, end = analysis_interval(duration, args.start_seconds, args.max_seconds,
                                   args.end_seconds, args.trim_end_seconds, args.full)
    start_frame = int(math.ceil(start * 30000 / 1001))
    end_frame = int(math.ceil(end * 30000 / 1001))
    if start_frame >= end_frame:
        raise ValueError("指定した区間に解析フレームがありません")
    for region in (args.guitar_roi, args.bass_roi):
        if region is not None:
            x, y, width, height = region
            if x + width > video["width"] or y + height > video["height"]:
                raise ValueError("ROIが元動画の範囲外です")
    has_audio = any(stream["codec_type"] == "audio" for stream in streams)
    if args.output_dir:
        output = args.output_dir.expanduser().resolve()
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise ValueError("出力先には新しいディレクトリまたは空のディレクトリを指定してください")
        output.mkdir(parents=True, exist_ok=True)
    else:
        parent = REPO / "out" / "upper_body"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{source.stem}_", dir=parent))
    prepared = output / "input"
    prepared.mkdir()
    seconds = end - start
    automatic_mode = not args.guitar_roi and args.left is None
    create_identities = automatic_mode and not args.identity_file
    left = args.left or "bassist"
    right = "guitarist" if left == "bassist" else "bassist"
    cameras = {}
    if args.guitar_roi:
        entries = [
            ("cam_guitar", args.guitar_roi, ["guitarist"]),
            ("cam_bass", args.bass_roi, ["bassist"]),
        ]
        pair = {"guitarist": "cam_guitar", "bassist": "cam_bass"}
    else:
        roles = (args.performers or []) if automatic_mode else [left, right]
        entries = [("cam_single", None, roles)]
        pair = {role: "cam_single" for role in roles}

    print(f"出力先: {output}\n推論デバイス: {device}\n解析区間: [{start:.3f}, {end:.3f}) 秒（元動画基準）", flush=True)
    for camera, region, performers in entries:
        target = prepared / f"{camera}.mp4"
        filters = []
        if region:
            x, y, width, height = region
            filters.append(f"crop={width}:{height}:{x}:{y}:exact=1")
        filters.extend([
            f"scale=w='2*trunc(min({args.max_width},iw)/2)':h=-2",
            "fps=30000/1001", "setsar=1", "setpts=PTS-STARTPTS",
        ])
        command = ["ffmpeg", "-nostdin", "-n", "-hide_banner", "-loglevel", "error",
                   "-noautorotate", "-i", str(source)]
        if not has_audio:
            command.extend(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono"])
        command.extend(["-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0"])
        # Keep the original clock and pre-roll for identity initialization before start.
        command.extend(["-t", str(end)])
        command.extend([
            "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-af", "aresample=async=1:first_pts=0,apad",
            "-shortest", "-movflags", "+faststart", str(target),
        ])
        print(f"[1/5] 解析用29.97 fps動画を作成: {camera}", flush=True)
        subprocess.run(command, check=True)
        cameras[camera] = {
            "path": str(target), "visible_performers": performers,
            "initial_left_to_right": performers,
        }

    shared_estimator = None
    identity_path = args.identity_file.expanduser().resolve() if args.identity_file else None
    if create_identities:
        print("[2/5] 人数を調べて初期領域JSONを自動作成", flush=True)
        shared_estimator = build_pose_estimator(
            {"backend": "mmpose", "model": "wholebody", "detector": None, "device": device},
            args.num_performers or len(args.performers or []) or 2)
        identity_document = discover_identities(
            prepared / "cam_single.mp4", shared_estimator, start, end, roles=args.performers,
            expected_count=args.num_performers, sample_count=args.identity_scan_samples,
            preview_path=output / "identity_preview.png", instrument_detector=instrument_detector)
        identity_document["source"] = str(source)
        identity_path = output / "identities.json"
        identity_path.write_text(json.dumps(identity_document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.performers = identity_document["performers"]
        anchors = [{"frame_idx": event["frame_idx"], "regions": event["regions"]}
                   for event in identity_document["anchors"]]
        cameras["cam_single"]["visible_performers"] = args.performers
        cameras["cam_single"]["initial_left_to_right"] = args.performers
        pair = dict.fromkeys(args.performers, "cam_single")
        print(f"検出人数: {len(args.performers)} / 初期時刻: {identity_document['anchors'][0]['time_sec']:.3f}秒\n"
              f"自動JSON: {identity_path}\n確認画像: {output / 'identity_preview.png'}", flush=True)
    else:
        print("[2/5] 指定済みの人物配置を使用", flush=True)

    if args.identities_only:
        print(f"完了: {identity_path}", flush=True)
        return

    import pandas as pd
    import yaml
    from musician_interaction.config import load_config
    from musician_interaction.pipeline import run_pipeline

    config = {
        "video": {"fps": "30000/1001", "start_timecode": None,
                  "max_seconds": None, "cameras": cameras},
        "pose": {"backend": "mmpose", "model": "wholebody", "detector": None,
                 "device": device, "keypoint_score_threshold": 0.30},
        "face": {"enabled": False}, "laeo": {"enabled": False},
        "instruments": {"keypoint_csv": {}},
        "audio": {"source_camera": next(iter(cameras)), "sample_rate": 48000, "hop_length": 512},
        "analysis": {
            "max_lag_sec": args.max_lag_seconds,
            "performer_cross_correlation": {
                "label": "single_video_pair", "cameras": pair, "motion_source": "2d_body_scale",
                "motion": {"minimum_body_scale_px": 20.0, "scale_reference": "track_median",
                           "smoothing": {"method": "gaussian", "radius_frames": 3,
                                         "gaussian_sigma_frames": 1.5}},
            },
            "periodic_synchrony": {"enabled": False},
        },
        "calibration": {"triangulate_if_available": False},
        "output": {"directory": str(output), "parquet": False,
                   "overlay_video": not args.no_overlay, "overlay_scale": 0.5},
    }
    config_path = output / "analysis_config.yaml"
    if automatic_mode:
        config["tracking"] = {"enabled": True, "anchors": anchors, "max_gap_sec": 1.0,
                              "warmup_from_start": not create_identities,
                              "motion_gate": .18, "appearance_gate": .6, "ambiguity_margin": .035}
        config["analysis"]["performer_cross_correlation"]["performers"] = args.performers
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    provenance = {"source": str(source), "max_seconds": seconds, "original_has_audio": has_audio,
                  "source_duration_sec": duration, "analysis_start_sec": start, "analysis_end_sec": end,
                  "trim_end_seconds": args.trim_end_seconds,
                  "guitar_roi": args.guitar_roi, "bass_roi": args.bass_roi,
                  "performers": args.performers, "identity_anchors": anchors,
                  "identity_file": str(identity_path) if identity_path else None,
                  "identity_source": "automatic" if create_identities else "manual_or_legacy",
                  "time_origin": "original video start; resampled to 30000/1001 fps",
                  "audio_note": "original audio" if has_audio else "synthetic silence; audio analyses are not meaningful"}
    (output / "input_metadata.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")

    print("[3/5] 姿勢推定 → 上半身速度 → Pearson相互相関", flush=True)
    run_pipeline(load_config(config_path), start_seconds=start, max_frames=end_frame - start_frame,
                 pose_estimator=shared_estimator)
    print("[4/5] 結果を確認", flush=True)
    correlations = pd.read_csv(output / "tables" / "performer_cross_correlation.csv")
    valid = correlations.dropna(subset=["correlation"])
    if correlations.empty:
        print("人物が1人のため、人物間の相関・ヒートマップはありません。姿勢・初期JSONは保存しました。")
    elif valid.empty:
        print("有効な相関値がありません。人物の検出・肩腰の欠損を重畳動画とqc_keypoints.csvで確認してください。")
    summaries = []
    for label, group in correlations.groupby("camera", sort=False):
        finite = group.dropna(subset=["correlation"])
        peak = finite.loc[finite["correlation"].abs().idxmax()] if not finite.empty else group.iloc[0]
        summary = {"pair": label, "performer_a": peak.get("performer_a", "guitarist"),
                   "performer_b": peak.get("performer_b", "bassist"),
                   "correlation": peak["correlation"], "lag_sec": peak["lag_sec"] if not finite.empty else None,
                   "n_samples": int(peak["n_samples"]) if not finite.empty else int(group["n_samples"].max()),
                   "status": "ok" if not finite.empty else "insufficient_data"}
        summaries.append(summary)
        print(f"{label}: r={summary['correlation']:+.4f}, lag={summary['lag_sec']}, "
              f"有効ペア={summary['n_samples']} ({summary['status']})")
    pd.DataFrame(summaries, columns=["pair", "performer_a", "performer_b", "correlation", "lag_sec", "n_samples", "status"]).to_csv(
        output / "tables" / "pair_summary.csv", index=False)
    print("[5/5] 全ペアの時間×lagヒートマップを作成", flush=True)
    subprocess.run([
        sys.executable, str(REPO / "plot_time_lag_correlation.py"), "--input-dir", str(output),
        "--window-seconds", str(args.heatmap_window_seconds), "--hop-seconds", str(args.heatmap_hop_seconds),
        "--max-lag-seconds", str(args.max_lag_seconds),
    ], check=True)
    print(f"完了: {output}\nヒートマップ: {output / 'time_lag_correlation'}")


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"解析環境の依存関係を読み込めません: {exc}\n"
                         "依存関係を導入済みのPythonを PYTHON_BIN=/path/to/python で指定してください。") from exc
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"外部コマンドが失敗しました（終了コード {exc.returncode}）。上のエラーを確認してください。") from exc
