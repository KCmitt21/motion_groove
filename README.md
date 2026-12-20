# 3視点・奏者インタラクション解析MVP

同期済み3視点映像から、ギタリスト／ベーシストの姿勢、頭部姿勢、粗い注視先、楽器点、
音響特徴と相互作用を解析する研究用Pythonパイプラインです。既定設定は先頭60秒を処理します。

> 注視先はFace Landmarkerの頭部姿勢による粗い代理指標で、眼球注視計測ではありません。
> `mock`姿勢は配線テスト専用の合成値で、研究結果に使用できません。

## 確認済み入力

| camera | file | view | frames |
|---|---|---|---:|
| `cam_guitar_close` | `GX010235.mov` | ギター寄り | 4037 |
| `cam_bass_close` | `GX010262.mov` | ベース寄り | 4037 |
| `cam_wide` | `GX010340.mov` | 2人全景（左bass、右guitar） | 4035 |

3本とも1920×1080、`30000/1001` fps、開始タイムコード`14:03:53:01`、48 kHz
モノラル音声です。パイプラインはタイムコードとfpsを開始時に検証し、同じ`frame_idx`を
ロックステップで読みます。全尺では最短の4035フレームで停止します。内蔵音声の先頭PTSは
映像0秒より約4.7秒遅いため、そのオフセットを`ffprobe`で取得して動画時刻へ戻します。各表の時刻は
コンテナPTSに依存せず、常に次式です。

```text
time_sec = frame_idx * 1001 / 30000
```

60秒設定では`frame_idx=0..1798`の1799フレームを対象にします。動画音声が映像より短い場合、
音声範囲外のフレーム特徴は欠損になります。

## 構成

```text
motion_groove/
├── configs/
│   ├── mvp.yaml                 # 実推論（RTMPose + Face Landmarker）
│   ├── mvp_mock.yaml            # 数秒の配線テスト
│   └── anipose.toml             # Anipose設定雛形
├── musician_interaction/
│   ├── video.py                 # fps/TC検証・3本ロックステップ読込
│   ├── pose.py                  # RTMPose WholeBody・人物ID固定
│   ├── face.py / gaze.py        # 頭部Euler角・粗い注視分類
│   ├── instruments.py           # 楽器5点CSVアダプタ
│   ├── audio.py                 # onset/RMS/spectral flux
│   ├── features.py              # 速度・相互相関・音/動作lag・イベント加算
│   ├── qc.py / outputs.py       # QC・表・動画・グラフ
│   ├── calibration.py           # ChArUco内部/外部校正
│   ├── triangulation.py         # 多視点DLT・再投影誤差
│   └── pipeline.py / cli.py
├── dlc/
│   ├── manage_project.py        # DLC作成/ラベル/学習/評価/推論
│   ├── export_interchange.py    # DLC CSV→本パイプライン形式
│   └── project_template.yaml    # 5点×guitar/bass
├── instrument_detector/
│   └── manage.py                # 5点姿勢推定の準備・学習・CSV出力
├── tests/
├── run_analysis.py
├── requirements-core.txt
├── requirements-pose.txt
├── requirements-instruments.txt
└── requirements-dlc.txt
```

## インストール

MediaPipe/OpenMMLabの対応範囲に合わせPython 3.11を使用します。既存の`.venv-motion311`
を再利用する場合も、次のコア依存を追加してください。

```bash
cd /Users/keishi-mac/code/motion_groove
python3.11 -m venv .venv-analysis
source .venv-analysis/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-core.txt
```

`mediapipe`はApple Silicon用wheelがある0.10.35へ固定しています。macOSのヘッドレス実行では
GPUサービスを作れない場合があるため、Face Landmarkerは別プロセスで実行し、ネイティブ障害が
解析本体を終了させないようにしています。

Face Landmarkerモデルを配置します（URLはMediaPipe公式配布物）。

```bash
curl -L \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task \
  -o models/face_landmarker.task
```

RTMPose環境はOpenMMLabのバイナリ互換性があるため、使用するPyTorchに合わせて分離することを
推奨します。Apple SiliconでMPS演算が非対応ならYAMLの`device: cpu`を維持してください。

```bash
python -m pip install "torch==2.2.2" "torchvision==0.17.2" openmim
PIP_CONSTRAINT=constraints-openmmlab.txt mim install "mmengine==0.10.7"
python -m pip install "setuptools==60.2.0" ninja
MMCV_WITH_OPS=1 PIP_CONSTRAINT=constraints-openmmlab.txt \
  python -m pip install --no-build-isolation "mmcv==2.1.0"
PIP_CONSTRAINT=constraints-openmmlab.txt mim install "mmdet==3.2.0"
# MMPose 1.3.2が依存する古いchumpyのPEP 517不具合を修正したcommit。
python -m pip install --no-build-isolation \
  "git+https://github.com/mattloper/chumpy.git@4228d703b622e172e843438fe0fada102979361a"
PIP_CONSTRAINT=constraints-openmmlab.txt \
  python -m pip install --no-build-isolation "mmpose==1.3.2"
python -c "from mmpose.apis import MMPoseInferencer; print('MMPose OK')"
```

`configs/mvp.yaml`はMMPose 1.3.2公式の`wholebody`別名を使用します。これは
RTMPose-m WholeBodyと既定のRTMDet-m検出器を選択します。別モデルを使う場合は、その版の
model-indexに登録された設定名または設定ファイルを指定します。

## 実行

### 単一動画の上半身速度・Pearson相互相関を一括実行

依存関係を導入した解析環境があれば、動画パスを引数に指定して実行できます。

```bash
./run_upper_body.sh movie/sutoikku_yorunikakeru.mp4
```

既定では人数を推定し、初期領域JSONを自動作成して、各人の姿勢推定と全組合せの相互相関を解析します。
手動でJSONを作る必要はありません。人物IDは初期フレームの画面左から`performer_01`, `performer_02`, ...です。
4人なら6ペア、3人なら3ペア、5人なら10ペアを出力します。
既定は先頭から最大60秒です。全尺は`--full`、CPU指定は`--device cpu`を使用します。
`--device auto`（既定）はCUDAが利用できればGPUを選びます。
解析後、`plot_time_lag_correlation.py`を自動実行して全ペアの時間×lagヒートマップを作成します。

```bash
./run_upper_body.sh /path/to/video.mp4 \
  --full --device cuda:0 \
  --output-dir out/my_upper_body_analysis
```

`--left bassist`または`--left guitarist`を明示すると従来の2人モードを使います。
固定切り抜きROIを指定した場合も従来の2人モードです。

ラッパーは`.venv-analysis-gpu/bin/python`、`.venv-analysis/bin/python`、`python3`の順に
実行環境を探します。別の環境は`PYTHON_BIN=/path/to/python ./run_upper_body.sh ...`で指定できます。
初回の姿勢モデル取得にはネット接続が必要です。詳細な引数は`./run_upper_body.sh --help`を参照してください。

元動画を変更せず、解析範囲だけを29.97 fps・最大幅1920 pxの解析用MP4へ変換します。
左右肩・左右腰の4点平均をGaussian平滑化し、身体サイズで正規化した中心速度から
最大±2秒のPearson相互相関を計算します。`--max-width`と`--max-lag-seconds`で変更できます。
顔・注視・3D・Wavelet解析は無効にし、既存の姿勢推定と相互相関の実装を使用します。
音声がない動画には無音トラックを補います。その場合、付随する音声関連の出力に解析上の意味はありません。

2人モードで他の人物も映る場合は、元動画のピクセル座標で人物別ROIを両方指定し、
それぞれの領域に対象人物だけが入るようにしてください。
ROIの形式は`左端x,上端y,幅,高さ`です。次の数値は指定形式の例であり、動画に合わせて変更が必要です。

```bash
./run_upper_body.sh movie/band.mp4 --max-seconds 60 \
  --guitar-roi 960,0,960,1080 \
  --bass-roi 0,0,960,1080
```

ROI使用時は`--left`は使いません。カット切替や大きな人物交差がある動画は、対象が安定して映る
区間を用意してください。人物IDは楽器の認識ではなく初期配置と位置の連続性で割り当てます。

出力先を省略すると`out/upper_body/<動画名>_<自動生成ID>/`を作ります。
指定した出力先が空でない場合は上書きせず停止します。主な出力は以下です。

- `analysis_config.yaml`, `input_metadata.json`: 実行設定・入力動画・ROI・変換条件
- `input/*.mp4`: 解析用動画（時刻0は元動画の先頭、フレーム番号は29.97 fps変換後）
- `tables/pose_keypoints_2d.csv`: 各人物の姿勢座標・信頼度
- `tables/motion_features.csv`: 上半身中心位置・正規化速度`speed_norm_s`
- `tables/performer_cross_correlation.csv`: 時間差ごとのPearson相関係数・有効標本数
- `graphs/performer_cross_correlation.png`: 相関曲線（正lagはベースが遅れる）
- `overlays/*.mp4`: 人物ID・姿勢の確認用動画（`--no-overlay`で省略）

最大絶対相関とlagを終了時に表示します。有効な相関がない場合もその旨を表示します。
相関値のp値は計算しません。採用前に重畳動画と`tables/qc_keypoints.csv`で人物ID・肩腰の欠損を確認してください。

#### 人数と初期領域JSONの自動作成

```bash
./run_upper_body.sh movie/sutoikku_yorunikakeru.mp4 \
  --start-seconds 3 --trim-end-seconds 23 \
  --output-dir out/yorunikakeru_auto
```

指定した解析区間の複数フレーム（既定32枚）を調べ、重複検出や低信頼度の人物を除外したうえで、
複数フレームで繰り返し検出された最大人数を採用します。冒頭付近を密に、残りの区間も間隔を空けて調べます。
採用人数が同時に映る早いフレームを初期指定に使い、肩・腰の4点が全員で有効なフレームがあれば優先します。
既定では人物IDを付けます。`--instrument-roles` を指定すると担当楽器も推定します。
判定された人数と初期時刻はコンソールに表示します。

出力先に以下を追加保存します。

- `identities.json`: 再利用可能な担当ID・初期領域・初期時刻。人数の推定根拠や調査フレームも記録
- `identity_preview.png`: 採用した初期フレームに、各人物のIDと領域を描いた確認画像

人数を指定したい場合は、座標を書かずに`--num-performers 4`だけを追加できます。
指定人数が同時に検出されるフレームを見つけられない場合は、別人数へ変更せず明示的に停止します。
`--identity-scan-samples 64`などで調べるフレーム数を増やすこともできます。

担当名が必要なら、選ばれる初期フレームでの左から右の順を指定します。座標JSONは自動作成します。

```bash
./run_upper_body.sh movie/sutoikku_yorunikakeru.mp4 \
  --performers bassist vocalist drummer guitarist \
  --start-seconds 3 --trim-end-seconds 23 \
  --output-dir out/yorunikakeru_named_auto
```

自動作成されたJSONは、次回の`--identity-file out/yorunikakeru_auto/identities.json`に指定できます。
担当IDもJSONから読み込むため、`--performers`は省略できます。既存の手動JSONも引き続き使用できます。
自動JSONには丸め誤差を避けるため`frame_idx`も保存します。初期時刻を手動編集するときは、この項目も
対応するフレーム番号に変更するか、削除して`time_sec`から計算させてください。

検出人数は**調べたフレームに同時に映る人物数の推定値**です。観客やスタッフを演奏者と自動で区別すること、
一度も同時に映らない奏者全員の人数を数えること、カットをまたいで人物IDを保証することはできません。
人数や服装・配置の違う動画でも同じコマンドを使えますが、`identity_preview.png`と重畳動画で結果を確認してください。
初期指定以前のフレームは人物が未割当てとなるため、姿勢・相関には欠損として残ります。
人物が1人ならJSONと姿勢は保存し、人物間のペアは0としてヒートマップを作りません。
人物がまったく検出できない場合は、その旨を表示して停止します。

#### 担当楽器の自動推定と複数動画の一括解析

解析に使うPython環境に、楽器検出用の依存関係を追加します。初回はOWLv2の重みを取得します。
`--instrument-model` に取得済みモデルのディレクトリを指定することもできます。

```bash
.venv-analysis-gpu/bin/python -m pip install -r requirements-instrument-roles.txt
```

`--instrument-roles` を付けると、採用した初期フレームの近くで人物を追い、複数フレームで手・胴体と
楽器の位置関係を照合します。ギター、ベース、ドラム、鍵盤、打楽器、管楽器、バイオリン、ボーカルを
推定対象にしています。マイクの位置をボーカルの手掛かりに使い、ギターとボーカルなどの兼任も記録します。
候補が競合する場合は `performer_01` などの人物IDを使い、担当を `unknown` として記録します。
同じ担当が複数人いる場合は `guitarist_01` のように連番を付けます。
JSONの `instrument_roles` に担当、候補スコア、支持フレーム数を保存します。スコアは判定の根拠の強さで、
正解確率ではありません。暗い照明、遮蔽、ギターとベースの見分け、観客の映り込みは確認画像で確認してください。

ディレクトリを渡すと、サブディレクトリを含めて動画を探し、ファイルごとに人数・担当・初期領域を推定します。
動画のパスを複数並べると、その動画だけを解析します。一括出力の親ディレクトリに `batch_summary.json` を
保存し、個別の失敗があっても残りの動画へ進みます。

```bash
# movie/ 以下を解析
./run_upper_body.sh movie --instrument-roles --output-dir out/movie_batch

# 指定した動画だけで初期領域JSONと確認画像を作成
./run_upper_body.sh movie/George_Porter_Jr.mp4 movie/George_Runnin.mp4 \
  --instrument-roles --identities-only --output-dir out/george_identities
```

#### 解析区間・末尾の除外・ヒートマップ

今回の動画で冒頭3秒と末尾14秒を除き、4人の全6ペアを解析する例:

```bash
./run_upper_body.sh movie/sutoikku_rosutoone.mp4 \
  --performers bassist vocalist drummer guitarist \
  --identity-file configs/sutoikku_rosutoone.identities.json \
  --start-seconds 3 --trim-end-seconds 14 \
  --heatmap-window-seconds 5 --heatmap-hop-seconds 0.2 \
  --output-dir out/sutoikku_performance
```

時刻はすべて元動画先頭を0秒とした秒数です。区間は開始を含み終了を含まない`[start,end)`です。

- `--start-seconds 30 --end-seconds 120`: 元動画の30〜120秒を解析
- `--start-seconds 30 --max-seconds 60`: 元動画の30秒から60秒間を解析
- `--start-seconds 3 --trim-end-seconds 14`: 元動画の3秒から、末尾14秒を除いた時刻まで解析
- `--start-seconds 30 --full`: 元動画の30秒から最後まで解析

`--max-seconds`、`--end-seconds`、`--trim-end-seconds`、`--full`は同時には指定しません。
いずれも省略すると開始時刻から最大60秒を解析します。対象動画は約236.52秒なので、
末尾14秒を除外した終了時刻は約222.52秒です。

4人追跡モードでは、開始時刻より前にある人物の初期指定を引き継ぐため、動画先頭から開始時刻まで
追跡のみを行います。この準備区間は相関計算・結果CSV・重畳動画には含めません。
解析用`input/*.mp4`は元動画の時刻を維持するため、先頭から終了時刻までを保持します。
`tables/*.csv`とヒートマップの時刻は元動画基準です。重畳MP4の再生時刻0は解析の最初のフレームに対応し、
その元動画内時刻は`manifest.json`の`first_time_sec`で確認できます。
`input_metadata.json`には指定区間、元動画の長さ、末尾の除外秒数を記録します。

ヒートマップは保存済み`tables/motion_features.csv`の正規化速度から、窓を動かしながらPearson相関を
再計算します。既定は約5秒窓・0.2秒刻み、lagは相互相関と同じ最大±2秒です。
窓幅は`--heatmap-window-seconds`、移動幅は`--heatmap-hop-seconds`で変更できます。
窓幅は20フレーム以上、移動幅は1フレーム以上が必要です。

出力先の`time_lag_correlation/`に、全6ペアそれぞれの`*_time_lag_correlation.png`と同名CSV、
計算条件を記録した`metadata.json`を保存します。横軸は元動画時刻、縦軸はlag、色はPearsonのr（−1〜1）です。
正lagはファイル名の後者が前者に遅れる対応を表します。両者の窓は指定区間内に収め、
カットや人物の手動再指定をまたぐ窓は使用しません。欠損・定数系列・有効ペア20未満は灰色で表示します。
区間が窓幅より短い場合も、計算不能であることを示したPNGと空のCSVを全ペア分出力します。

各PNGの下2段には、ペア名の前者を上段、後者を下段に表示します。
横軸はヒートマップと共通の元動画時刻です。縦軸は、上半身の中心の正規化速度の
x・y成分から求めた速さ `sqrt(vx² + vy²)` から、奏者ごとに描画区間内の有効フレームで求めた
平均の速さを引いた値（1/s）です。欠損や場面境界では折れ線が途切れます。

姿勢推定をやり直さず、既存の結果からヒートマップだけを生成することもできます。

```bash
.venv-analysis-gpu/bin/python plot_time_lag_correlation.py \
  --input-dir out/sutoikku_performance \
  --window-seconds 5 --hop-seconds 0.2
```

従来の`plot_time_lag_correlations.py`（複数形）でも同じコマンドを使えます。
以前の`upper_body_motion_robust.csv`・`summary.csv`を使う区間別描画も引き続き利用できます。

#### 複数曲の時間×Lagヒートマップから赤一色と赤青の反復を抽出

`out/movie_direct_gpu` のペア別CSV・上半身速度・音声特徴量を使って、曲ごとの検出区間を比較します。

```bash
OPENBLAS_NUM_THREADS=1 .venv-analysis-gpu/bin/python analyze_lag_patterns.py \
  --input-dir out/movie_direct_gpu --output-dir out/movie_direct_gpu_lag_patterns --jobs 8
```

| 出力 | 内容 |
| --- | --- |
| `intervals.csv` | 曲・ペア・検出区間、元動画での時刻、場面ID、相関の強さ、速度の増減、赤青の周期と相対位相、確認用の動画・ヒートマップのパス |
| `motion_context.csv` | 曲・ペア・場面ID・曲中の位置・動きの分類別の判定可能時間と赤一色／赤青の時間・割合 |
| `periodic_beats.csv` | 曲・ペア・拍換算した周期の分類ごとの時間と割合、区間の長さと位相持続の中央値 |
| `song_summary.csv`・`pair_summary.csv` | 曲別・ペア別の判定可能時間、検出数、出現率、周期と持続時間の要約 |
| `comparison.png` | 動き別の赤一色の割合、拍換算周期の分布、赤青の区間長と位相持続時間の関係 |
| `metadata.json` | 計算条件と処理件数 |

- 既定では全Lagで相関があり、各Lagで相関窓の80%以上の有効フレームがある列を判定します。赤一色は全Lagで `r > 0` です。赤の濃さで絞る場合は `--red-min-r 0.1` のように指定できます。判定不能なペアも集計に残し、出現率は空欄になります。
- 赤青はLag方向のFFTから周期候補を求め、正弦波の当てはまりと、同程度の間隔で続く正負の極値4点以上を確認します。既定の探索範囲は0.25〜2秒、さらにLag全幅に2周期以上収まる範囲です。近い周期の連続列をまとめ、隣接列で周期の比が1.2を超えた箇所、欠損、場面・追跡区間の境界で区間を分けます。`--min-duration-sec` で最短区間を指定できます。
- `start_sec`・`end_sec` は列の中心の前後0.5移動幅を含む元動画時刻、`source_a_start_sec`・`source_a_end_sec` は実際の相関窓が覆う範囲です。約0.2秒刻みの各列には約5秒分の運動が含まれます。追跡動画の再生時刻は元動画時刻から `tracking_video_zero_sec` を引いて求めます。
- 赤一色の候補は `intervals.csv` の `pattern=red` で絞れます。`both_speed_up`／`both_slow_down` は窓の最初と最後の各4分の1を比べた2人の速度変化です。`both_high_speed`／`both_low_speed` は各奏者の曲内の窓平均速度の上位／下位四分位を使います。`vertical_displacement_share_a/b` は上半身中心の縦方向の変位の割合です。`opening`・`middle`・`ending` は解析時間の3等分です。ジェスチャー名やサビなどの確認には動画時刻を使います。
- 赤青の `period_beats` はLag方向の周期を音声の拍間隔で割った値です。区間中央付近の推定拍が使える場合は `tracked_beats`、曲全体のテンポを使った場合は `song_estimate` が記録されます。拍推定の倍・半分の曖昧さを修正する場合は、曲ディレクトリ名の `song_id` と `bpm` を持つCSVを `--tempo-overrides` に渡せます。推定拍数は代表的な拍数の±12.5%に入る場合に分類します。拍が得られない周期区間は `unavailable` です。
- `phase_resultant_length` が1に近いほど相関ピークの相対位相がそろっています。`phase_stable_span_sec` は区間の円平均位相の±45°に収まる最長の連続時間です。1列の区間では持続指標は空欄になります。正のピークLagは後者が遅れる対応を表し、周期区間では1周期で折り返した値です。隣接する窓は重複するため、位相指標は持続の記述に使います。

部分実行は `--song 131 --output-dir out/lag_patterns_131` のように曲フォルダ名または一意の接頭辞を選べます。曲別の出現率は複数ペアの判定可能時間の合計を分母にします。

保存済みの集計から赤青の反復に絞った比較図を作るには、次を実行します。

```bash
.venv-analysis-gpu/bin/python plot_lag_pattern_insights.py --results-dir out/movie_direct_gpu_lag_patterns
```

- `periodic_comparison.png` は動き別と元動画の3等分別の出現率、0.1拍幅の周期分布、区間長別の位相持続を示します。周期分布は検出時間で重み付けし、淡い帯は代表拍数の分類範囲を示します。位相持続の図は複数列の区間を対象に、全区間で平均位相の許容範囲に収まった件数を表示します。
- `periodic_example.png` は位相の持続が最長の区間と、その中央付近のLagと相関係数の曲線を示します。

#### 移動する4人を追跡して全6ペアを解析

```bash
./run_upper_body.sh movie/sutoikku_rosutoone.mp4 \
  --performers bassist vocalist drummer guitarist \
  --identity-file configs/sutoikku_rosutoone.identities.json \
  --full --output-dir out/sutoikku_four_people
```

`--performers`モードは全画面で毎フレーム人物を検出し、移動予測・胴体の色と明るさの特徴・
Hungarian法による1対1対応で担当IDを維持します。初期領域は人物を担当に対応づけるためだけに使い、
その後の人物は領域外へ移動しても追跡します。固定切り抜きROIとの併用はできず、`--left`は使いません。
追跡先が曖昧な場合や見失った場合は欠損として記録し、画面左からの順でIDを付け直しません。

対象動画用の`configs/sutoikku_rosutoone.identities.json`は、暗い冒頭を避けた3秒時点における
4人の領域を指定しています。初期指定より前の0〜3秒は追跡・相関の有効データに含まれません。
領域は元動画の幅・高さをそれぞれ1とした`[x,y,width,height]`です。1920 pxへの縮小時も指定は変わりません。
別動画や編集後の動画には、その動画の人物位置に合わせたJSONを用意してください。

途中で誤対応を見つけたら、JSONの`anchors`へ時刻と人物領域を追記して再実行できます。
最初の指定は全員分、その後は修正したい人物だけでも指定できます。時刻は元動画先頭からの秒数で、
昇順に指定します。指定フレームから約1秒以内に領域内で検出された人物を担当に対応づけます。
検出されない人を領域指定だけで補うことはできません。

```json
{
  "anchors": [
    {"time_sec": 3.0, "regions": {
      "bassist": [0.12, 0.10, 0.22, 0.80],
      "vocalist": [0.32, 0.05, 0.20, 0.95],
      "drummer": [0.54, 0.22, 0.14, 0.53],
      "guitarist": [0.68, 0.10, 0.25, 0.85]
    }}
  ]
}
```

JSONを省略すると、全員が同時に検出された最初のフレームで、`--performers`の指定順を画面左からの
順番として初期化します。担当楽器の自動分類ではありません。
似た服装の人物が完全に重なる場面や大きなカット切替では、色・位置だけでIDを保証できません。
`overlays/cam_single.mp4`で人物IDを確認し、必要に応じて時刻付き指定で修正してください。
ドラムなど肩・腰が隠れるフレームは、4点すべてが信頼度閾値を満たさない限り上半身速度を計算しません。

追加の出力:

- `tables/person_tracking.csv`: 各フレームの担当ID・追従する人物領域・対応コスト・追跡状態
- `tables/qc_tracking.csv`: 人物別の追跡欠損率（初期指定前も含む）・追跡区間数
- `tables/performer_cross_correlation.csv`: 全ペアの`performer_a`, `performer_b`, lag別相関・有効標本数
- `tables/pair_summary.csv`: 全ペアの最大絶対相関・lag・有効標本数。計算不能のペアも欠損として残す
- `graphs/pairwise_cross_correlations.png`: 全6ペアを分けた相関曲線
- `time_lag_correlation/*.png`, `*.csv`: 全6ペアの時間×lagヒートマップと対応する相関値

正lagは**performer_bがperformer_aに遅れる**ことを表します。人物を再対応づけた境界では平滑化と
速度差分を分断し、カットや手動修正の境界をまたぐlagのサンプルも相関から除外します。
値は身体サイズで正規化した上半身中心の速度の相関であり、関節角度や移動方向そのものの相関ではありません。

### 同期済み複数視点の解析

まず入力だけ検証します。

```bash
python run_analysis.py validate --config configs/mvp.yaml
python run_analysis.py face-check --config configs/mvp.yaml --image /path/to/frame.jpg
```

依存や出力配線を短時間で確認します。これは合成姿勢であり、解析値ではありません。

```bash
python run_analysis.py run --config configs/mvp_mock.yaml --max-seconds 2
```

実推論の1分MVP:

```bash
python run_analysis.py run --config configs/mvp.yaml --max-seconds 60
```

動画途中から解析する場合は、動画先頭を0秒とした開始時刻を`--start-seconds`で指定します。
未指定時は従来どおり0秒から開始します。次の例は30秒地点から60秒間を解析します。

```bash
python run_analysis.py run --config configs/mvp.yaml --start-seconds 30 --max-seconds 60
```

指定時刻以降で最初のフレームから処理を始めるため、開始フレームは
`ceil(start_seconds * 30000 / 1001)`です。出力表の`frame_idx`と`time_sec`は切り出し後の
0始まりにはせず、元動画に対する絶対フレーム番号・絶対時刻を保持します。

全尺はYAMLの`max_seconds: null`にするか、十分大きな値を指定します。どの場合も最短動画の
終了で停止します。別WAVを使う場合は`audio.wav_path`へ指定し、動画0秒に対するWAV先頭時刻を
`audio.wav_offset_sec`へ指定します。

## 人物IDと注視分類

実画像を確認した初期条件を`visible_performers`と`initial_left_to_right`に記載済みです。
最初の有効フレームを左右順で意味IDへ割り当て、以後は有効な身体点の中心と直前位置の距離が
最小になる対応を選びます。閉塞後の再登場や大きな交差は重畳動画で必ず確認してください。

全画面では顔が小さすぎるため、MMPose WholeBodyの顔68点から人物別ROIを作り、余白を付けて
`256x256`へ拡大した画像だけをFace Landmarkerへ入力します。検出ランドマークは元フレーム座標へ
戻してから、6顔点をPnPへ入力してyaw/pitch/rollを推定します。ROI作成時点で人物IDが確定して
いるため、検出顔はその人物へ直接割り当てます。MMPoseが短時間欠損した場合は直前ROIを再利用し、
検出失敗時は別の余白倍率で再試行します。

```yaml
face:
  roi:
    enabled: true
    scale: 2.5
    retry_scales: [3.5]
    min_size_px: 96
    output_size: 256
    reuse_frames: 5
```

### LAEO連続スコア

相互注視の主解析には、カメラ基準のyaw分類ではなく`laeo_by_time`を使います。PnPの回転から
顔前方の単位ベクトル`g_A`, `g_B`、PnPの並進から同一カメラ座標系の顔位置を得て、顔AからB、
BからAへのベクトルとの角度`theta_A`, `theta_B`（度）を計算します。各人物のスコアと相互スコアは
次式です。

```text
p_A = exp(-(theta_A ** 2) / (2 * sigma_deg ** 2))
p_B = exp(-(theta_B ** 2) / (2 * sigma_deg ** 2))
laeo_score = p_A * p_B
```

```yaml
laeo:
  enabled: true
  cameras: [cam_wide]
  performers: [bassist, guitarist]  # 順にA, B
  sigma_deg: 25.0
  smoothing:
    method: gaussian                # moving_averageも指定可能
    radius_frames: 10               # 前後10フレーム
    gaussian_sigma_frames: 4.0
    max_gap_frames: 3               # 両端が有効な1〜3フレームの欠損を線形補間
  close_reference:
    enabled: true
    minimum_track_frames: 3
    weight_when_both: 0.5
    smoothing: {method: gaussian, radius_frames: 10, gaussian_sigma_frames: 4.0}
    performers:
      bassist:
        camera: cam_bass_close
        yaw_deg: -46.2
        pitch_deg: 10.5
        sigma_yaw_deg: 15.0
        sigma_pitch_deg: 10.0
      guitarist:
        camera: cam_guitar_close
        yaw_deg: 40.6
        pitch_deg: 4.4
        sigma_yaw_deg: 15.0
        sigma_pitch_deg: 10.0
```

`laeo_by_time.csv`には`timestamp`, `theta_A`, `theta_B`, `p_A`, `p_B`, `laeo_score`と、
短い欠損だけを補った`laeo_score_interpolated`、補間箇所を示す
`laeo_score_was_interpolated`、平滑化後の`laeo_score_smoothed`を保存します。両端に有効値がある
`max_gap_frames`以下の連続NaNだけを線形補間してから中央窓で平滑化し、長い欠損、区間端の欠損、
フレーム番号が不連続な箇所は補間しません。`head_pose_gaze`にも監査用としてPnPの顔位置と
顔方向ベクトルを保存します。

close映像は人物ごとの参照yaw/pitchとの差をGaussianスコアにし、`head_pose_angle_outlier`と
`minimum_track_frames`未満の短い検出列を除外してから時間平滑化します。closeとwideが両方有効なら
人物ごとに重み付き幾何平均を取り、closeが欠損・除外されたときはwideへフォールバックします。
逆にwideだけが欠損した場合もcloseを使用します。`p_A_source`, `p_B_source`には各フレームで
`blend / close / wide / missing`のどれを使ったかを保存し、closeの生値・平滑化値とwide単独値も
同じCSVへ残します。close参照値は初期値なので、十分な目視ラベルから再推定してください。

既存の顔姿勢・wide LAEO表へ融合だけを再適用する場合は、重い動画推論をやり直す必要はありません。

```bash
python run_analysis.py laeo-fuse --config configs/mvp_gpu.yaml
```

PnP位置は標準顔モデルと近似焦点距離から求める単眼3D推定であり、厳密な実空間座標ではありません。
そのため`sigma_deg`は目視ラベルを用いて調整し、奥行き差が大きい配置ではカメラ内部パラメータを
使った評価も検討してください。

従来の可視化・レポートとの互換性のため、頭向き、相手の2D方向、
自楽器点から`partner / own_instrument / forward / downward / unknown`へ分類します。閾値は
`gaze`節にありますが、これはLAEOの主スコアではありません。DLC点が未指定の場合、自楽器判定に
必要な点は欠損になり、無理に補いません。

固定配置の`cam_wide`では、画像上の人物間ベクトルではなく、相手を見ていることが既知のフレーム
から求めた人物別のyaw/pitch中央値を使えます。既知フレームを`head_pose_gaze.csv`から選び、
中央値を次のように設定します。許容角は既知フレームのばらつきを確認して調整してください。

```yaml
gaze:
  reference_angles:
    cam_wide:
      bassist:
        partner:
          yaw_deg: -40.0       # 既知フレームの中央値に置き換える
          pitch_deg: 2.0       # 既知フレームの中央値に置き換える
          yaw_tolerance_deg: 20.0
          pitch_tolerance_deg: 15.0
      guitarist:
        partner:
          yaw_deg: 40.0        # 既知フレームの中央値に置き換える
          pitch_deg: 2.0       # 既知フレームの中央値に置き換える
          yaw_tolerance_deg: 20.0
          pitch_tolerance_deg: 15.0
```

同じ人物の下へ`forward`、`downward`、`own_instrument`も同じ形式で追加できます。複数の参照状態の
許容範囲が重なった場合は、yaw/pitchの正規化距離が最も小さい状態を採用します。

`reference_angles`にカメラ名がある場合、そのカメラでは従来の画像ベクトル方式へフォールバック
しません。人物の参照値が未設定なら`unknown_reason=reference_profile_missing`、参照楕円の外なら
`outside_reference_tolerance`になります。また、`head_pose_quality`で設定した絶対角上限を超えた
PnP結果は`head_pose_angle_outlier`として分類から除外します。

## 楽器5点姿勢推定

楽器の移動、向き、ネックの上下動を得るため、`guitar` / `bass`の2クラスと、各楽器に共通する
`body_center, bridge, neck_joint, nut, head_tip`の5点をYOLO Poseで推定します。各クラスについて
1フレームに複数インスタンスがある場合、矩形confidenceが最大の1つを採用します。

UltralyticsとPyTorchは専用環境へ分離します。Apple Siliconでは`mps`を試せますが、Pose学習で
問題が発生する場合は各コマンドの`--device mps`を`--device cpu`へ変更してください。

```bash
cd /Users/keishi-mac/code/motion_groove
python3.11 -m venv .venv-instruments
source .venv-instruments/bin/activate
python -m pip install -U pip
python -m pip install -r requirements-instruments.txt
```

データセット構造を作り、3本の動画から1秒間隔でアノテーション画像を抽出します。

```bash
python -m instrument_detector.manage init-dataset --output datasets/instruments_pose
python -m instrument_detector.manage extract \
  --video cam_guitar_close=movie/exp_2026_08_29/GX010235.mov \
  --video cam_bass_close=movie/exp_2026_08_29/GX010262.mov \
  --video cam_wide=movie/exp_2026_08_29/GX010340.mov \
  --output datasets/instruments_pose/raw/images \
  --interval-sec 1.0
```

CVAT、Ultralytics Platform等で矩形と5点を付け、YOLO pose形式で
`datasets/instruments_pose/raw/labels`へ保存します。クラス番号は`0=guitar`, `1=bass`です。
点の順序は以下で固定します。

```text
0 body_center
1 bridge
2 neck_joint
3 nut
4 head_tip
```

ラベル1行は次の形式で、矩形と点座標は画像サイズで0〜1へ正規化します。各点の`v`は
`0=未指定`, `1=遮蔽されているが位置を指定`, `2=可視`です。

```text
class_id box_x box_y box_w box_h \
  p0_x p0_y p0_v p1_x p1_y p1_v p2_x p2_y p2_v \
  p3_x p3_y p3_v p4_x p4_y p4_v
```

対象楽器がない画像にも空の`.txt`を置きます。close画像では写っている自楽器だけ、wide画像では
ギターとベースの両方を囲みます。照明変化、遮蔽、モーションブラー、画面端を含めてください。
ラベル後、80%/20%へ分割します。

```bash
python -m instrument_detector.manage split \
  --dataset datasets/instruments_pose \
  --validation-fraction 0.2 \
  --seed 29
```

COCO keypoints事前学習済みの軽量YOLO26n-poseを初期値として、2クラス・5点へ追加学習します。
初回は`yolo26n-pose.pt`が自動ダウンロードされます。

```bash
python -m instrument_detector.manage train \
  --data datasets/instruments_pose/dataset.yaml \
  --model yolo26n-pose.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 8 \
  --device mps
```

既定では最良weightが`models/instrument_detector/yolo26n_pose/weights/best.pt`へ保存されます。
検証データで矩形mAPに加えてpose mAPを確認します。

```bash
python -m instrument_detector.manage validate \
  --model models/instrument_detector/yolo26n_pose/weights/best.pt \
  --data datasets/instruments_pose/dataset.yaml \
  --device mps
```

3カメラすべてを推論し、カメラ別CSVと確認用MP4を作ります。`--ema-alpha 0.35`は連続検出中の
全5点を指数移動平均で平滑化します。生の推定点を保存する場合は既定値の`1.0`を指定します。

```bash
python -m instrument_detector.manage infer-config \
  --config configs/mvp.yaml \
  --model models/instrument_detector/yolo26n_pose/weights/best.pt \
  --output-dir out/dlc \
  --preview-dir out/dlc/previews \
  --confidence 0.50 \
  --keypoint-confidence 0.50 \
  --ema-alpha 0.35 \
  --device mps
```

生成CSVは`frame_idx,instrument,keypoint,x,y,score`形式で、検出フレームごとに5点を出力します。
`configs/mvp.yaml`を次のように変更してから本解析を再実行します。

```yaml
instruments:
  keypoint_csv:
    cam_guitar_close: out/dlc/cam_guitar_close.csv
    cam_bass_close: out/dlc/cam_bass_close.csv
    cam_wide: out/dlc/cam_wide.csv
  score_threshold: 0.50
```

```bash
source .venv-analysis/bin/activate
python run_analysis.py run --config configs/mvp.yaml --max-seconds 60
```

採用前に`out/dlc/previews/*.mp4`で矩形と5点、楽器の取り違え、遮蔽直後の飛びを確認し、
`qc_instruments.csv`の各点の欠損率・低信頼度率を確認してください。なお現在の
`own_instrument`は「頭部pitchが下向きで、同フレームに自楽器中心が存在する」という粗い分類で、
眼球が実際に楽器を注視したことまでは保証しません。

本解析を再実行すると、追加で以下を生成します。

- `tables/instrument_motion_features.csv`: フレームごとの楽器軸角、ネック角、先端高さ、上向き速度、角速度
- `tables/instrument_motion_events.csv`: 上昇区間と周期揺れ区間。`near_end=True`は動画末尾5秒以内
- `graphs/instrument_orientation_and_height.png`: 楽器軸角とヘッド先端高さの時系列

主な列の定義は次のとおりです。

- `axis_angle_deg`: `body_center`から`head_tip`への画像平面上の角度。上向きを正とする
- `neck_angle_deg`: `neck_joint`から`head_tip`への角度
- `head_tip_height_norm`: 画面下端0、上端1としたヘッド先端高さ
- `head_tip_vertical_speed_norm_s`: 画像対角長で正規化した上向き速度
- `instrument_rise`: 平滑化した上向き速度が閾値以上で0.2秒以上継続した区間
- `visual_oscillation`: ネック角の3〜9 Hz帯パワー比と角度RMSが閾値以上の区間

閾値は`configs/mvp.yaml`の`analysis.instrument_motion`で変更します。`visual_oscillation`は
ビブラート候補となる視覚的な周期揺れであり、音高ビブラートそのものの判定ではありません。
演奏上のビブラートを確定する場合は、音声から基本周波数を推定し、周期的な音高変動と同時刻かを
照合する必要があります。

## DeepLabCut楽器5点

楽器ごとの点は`body_center, bridge, neck_joint, nut, head_tip`です。DLCはGUI・学習依存が
大きいため別環境を推奨します。

```bash
python3.11 -m venv .venv-dlc
source .venv-dlc/bin/activate
python -m pip install -r requirements-dlc.txt
python dlc/manage_project.py create --videos movie/exp_2026_08_29/*.mov
# 生成config.yamlへ dlc/project_template.yaml のindividuals/bodyparts/skeletonを反映
python dlc/manage_project.py extract --config dlc/projects/.../config.yaml
python dlc/manage_project.py label --config dlc/projects/.../config.yaml
python dlc/manage_project.py train --config dlc/projects/.../config.yaml
python dlc/manage_project.py evaluate --config dlc/projects/.../config.yaml
python dlc/manage_project.py infer --config dlc/projects/.../config.yaml --videos movie/exp_2026_08_29/*.mov
python dlc/export_interchange.py DLC_OUTPUT.csv out/dlc/cam_wide.csv
```

変換後CSVを`instruments.keypoint_csv.cam_wide`等へ指定します。学習前に照明、閉塞、左右端、
高速運動を含むフレームを各カメラから抽出し、評価誤差とlikelihood分布を確認してください。

## 校正と3D

現時点では校正画像がないため、通常実行では3Dを`skipped`としてマニフェストへ記録します。
同じ解像度・レンズ設定・フォーカスでChArUco板を全3台に同時提示し、画像を同じファイル名で
次のように置きます。板の実寸はYAMLと一致させてください。

```text
calibration/images/
├── cam_guitar_close/000001.png ...
├── cam_bass_close/000001.png ...
└── cam_wide/000001.png ...
```

```bash
python run_analysis.py calibrate --config configs/mvp.yaml
python run_analysis.py triangulate --config configs/mvp.yaml \
  --keypoints out/mvp/tables/pose_keypoints_2d.csv \
  --output out/mvp/tables/keypoints_3d.csv
```

内部校正は各カメラ8枚以上、外部校正は各ペア5組以上の有効検出を要求します。OpenCVの多視点
DLTは2ビュー以上かつ信頼度閾値以上のみ三角測量し、`n_views`とカメラ別再投影誤差を保存します。
Aniposeを使う場合は`configs/anipose.toml`を実際のフォルダ構成へ合わせてください。

### 校正板なしの既存映像からの事後3D復元

撮影時のChArUco校正がなく、カメラを既に動かした場合は、同期済みの元映像に写る静止背景を
使う事後自己校正を実行できます。人物領域を2D姿勢点からマスクし、複数時刻のSIFT対応点、
MAGSACによるFundamental matrix、共有焦点距離の自己校正、Essential matrixからカメラ姿勢を
推定します。wideを基準座標とし、3台すべてに対応する背景点からwide--各closeのbaseline scaleを
揃えた後、頭部5点と肩・腰4点を三角測量します。

既存の姿勢推論結果を使うため、重い姿勢推論の再実行は不要です。

```bash
.venv-analysis-gpu/bin/python run_analysis.py posthoc-3d \
  --config configs/mvp_gpu.yaml
```

既定の出力先は`out/mvp_gpu/posthoc_3d/`です。主な出力は次のとおりです。

- `calibration/posthoc_calibration.json`: 推定内部・外部パラメータと仮定
- `tables/posthoc_background_matches`: 背景特徴対応とFundamental matrixのinlier判定
- `tables/posthoc_calibration_pairs`: カメラ対別の対応数・Sampson誤差
- `tables/keypoints_3d`: 共通scene座標の頭部・肩・腰3D点
- `tables/qc_reprojection`: 再投影誤差、三角測量角度、採否理由
- `graphs/periodic_synchrony_wavelet.png`: 事後3D胸郭前後位置による周期同期

これは校正板を用いたmetric 3Dではありません。全カメラが同じrectilinear画角、主点が画像中心、
レンズ歪みが無視できることを仮定し、絶対距離には任意の全体scaleが残ります。処理は共通scaleを
作れない場合、Essential matrixの特異値整合性が悪い場合、または再投影誤差・三角測量角度が閾値を
外れる点を受理しません。結果を使う際は`posthoc_calibration_pairs`と`qc_reprojection`を併記し、
校正板による3Dとは明確に区別してください。

## 出力と品質管理

`out/mvp/`以下へCSV（`pyarrow`があればParquetも）、カメラ別重畳MP4、PNGグラフ、
`manifest.json`を保存します。主な表は以下です。

- `pose_keypoints_2d`, `head_pose_gaze`, `instrument_keypoints_2d`
- `laeo_by_time`: 相手方向との角度、人物別確率、元のLAEOスコア、時間平滑化後スコア
- `audio_features`, `audio_onsets`, `motion_features`
- `performer_cross_correlation`: `cam_guitar_close`のguitaristと
  `cam_bass_close`のbassistを同期フレームで結合して計算。正lagは「bassがguitarに遅れる」
- `audio_motion_lag`: 正lagは「動作が音に遅れる」
- `onset_triggered_average`: 発音時刻0秒基準のイベント同期加算
- `qc_keypoints`, `qc_faces`, `qc_instruments`: 欠損率・低信頼度率
- `qc_sync`: 全体/序盤/終盤の音声オフセットと推定ドリフト
- `qc_reprojection`: 3D実行時の再投影誤差と警告
- `periodic_synchrony_signal`: 符号付き身体位置と解析用標準化信号
- `wavelet_coherence`: 拍・小節帯域のcoherence、relative phase、有意領域
- `wavelet_significant_regions`: surrogate cluster検定で得た領域と補正p値
- `periodic_synchrony_summary`: 区間・帯域別の有意割合、relative phase、PLV

低信頼度座標は生値表には残しますが、速度・三角測量には使用しません。欠損区間をまたぐ速度は
計算せず、相関には両系列が有効な標本だけを使います。最終的な採用前に重畳動画、ID交差、
顔角の符号、DLC点、同期ドリフト、再投影誤差を試行ごとに確認してください。

演奏者間相互相関の上半身位置は、左右肩・左右腰の4点がすべて信頼度閾値以上のフレームだけで
作ります。位置は4点平均、身体スケールは「肩幅と、肩中点―腰中点距離の平均」のtrack中央値です。
位置を欠損区間をまたがないGaussian窓で平滑化してから差分を取り、px/sを身体スケールで割った
body-length/s相当の速度を`speed_norm_s`として使用します。4点の一部だけを平均することはなく、
無効フレームとその境界では速度を欠損にします。

`analysis.performer_cross_correlation.motion_source: auto`では、校正ファイルがあり、wide＋対応closeの
2視点以上から4点を三角測量できる場合は3D中心速度へ自動切替します。校正がない場合は上記の
close別2D身体スケール方式へフォールバックします。`2d_body_scale`または`3d`で明示指定も可能です。
`3d`を指定して校正済みtrackを作れない場合は、暗黙に2Dへ戻さずエラーにします。

### 周期的身体同期

`analysis.periodic_synchrony`は、テンポを音声spectral fluxから推定し、拍周波数と小節周波数の
Morlet Wavelet coherenceを計算します。自己相関を維持したまま人物間の時刻対応を壊す循環シフト
surrogateを作成し、時間―周波数平面全体に対するcluster最大統計量で有意領域を判定します。
relative phaseとPLVは、その有意領域内だけで集計します。正の位相遅延は「bassがguitarに遅れる」
という定義です。

校正済み3Dがあれば、肩・腰から求めた身体前後軸へ上半身中心を射影します。校正がない場合は、
正面close映像の見かけの胴体サイズを符号付き奥行き代理値として使用します。この2D値は身体回転や
姿勢変化の影響を受けるため、物理的な前後距離ではなく、`manifest.json`にも警告を記録します。

既存の姿勢推論結果から周期同期だけを再計算する場合、姿勢推論の再実行は不要です。

```bash
.venv-analysis-gpu/bin/python run_analysis.py periodic-synchrony \
  --config configs/mvp_gpu.yaml
```

主な図は`graphs/periodic_synchrony_wavelet.png`と`graphs/periodic_synchrony_plv.png`です。
surrogate数は設定の`surrogate_count`、またはコマンドの`--surrogates`で変更できます。

区間別相互相関の平均位置、速度時系列、lag整列系列、散布図と、寄与の大きい箇所のclose映像を
再生成する場合は次を実行します。

```bash
.venv-analysis/bin/python visualize_segment_correlations.py
```

解析済みの`head_pose_gaze.csv`から、頭向きの時系列、分類別集計、ワイド映像で両者が同時に
`partner`となる区間を別表へ整理できます。

```bash
python run_analysis.py head-summary \
  --input out/mvp/tables/head_pose_gaze.csv \
  --output-dir output/tables \
  --camera cam_wide
```

`mutual_facing`は、同一フレームでベーシストとギタリストの両方が`partner`に分類された場合のみ
`True`です。片方だけの場合は`one_sided_partner=True`として区別します。
`head_direction_by_time`にはフレーム別の`unknown_reason`、`unknown_reason_summary`にはカメラ・人物・
理由別の件数、全フレーム比率、unknown内比率を保存します。古い`head_pose_gaze.csv`も読み込めますが、
当時の詳細理由は`reason_not_recorded`として扱います。

## テスト

```bash
python -m unittest discover -s tests -v
python -m compileall -q musician_interaction instrument_detector dlc run_analysis.py
```
