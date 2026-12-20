#!/usr/bin/env bash
set -u

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
movie_dir="$repo_dir/movie"
yt_dlp="$repo_dir/.venv-download/bin/yt-dlp"
mkdir -p -- "$movie_dir" || exit 1

time_seconds() {
    [[ "$1" =~ ^([0-9]{2}):([0-5][0-9]):([0-5][0-9])$ ]] || return 1
    printf '%d\n' "$((10#${BASH_REMATCH[1]} * 3600 + 10#${BASH_REMATCH[2]} * 60 + 10#${BASH_REMATCH[3]}))"
}

split_clip() (
    local name="$1" start_time="$2" end_time="$3" source_name="$4"
    local start end duration temporary
    local source="$movie_dir/$source_name.mp4" destination="$movie_dir/$name.mp4"
    if [[ -z "$name" || "$name" == */* || -z "$source_name" || "$source_name" == */* ]]; then
        printf '曲名と元動画名を拡張子なしで指定してください: %s|%s\n' "$name" "$source_name" >&2
        return 1
    fi
    if [[ "$name" == "$source_name" ]]; then
        printf '曲名と元動画名には別の名前を付けてください: %s\n' "$name" >&2
        return 1
    fi
    if ! start=$(time_seconds "$start_time") || ! end=$(time_seconds "$end_time") || (( end <= start )); then
        printf '%s: 開始・終了を HH:MM:SS で指定し、終了を開始より後にしてください。\n' "$name" >&2
        return 1
    fi
    if [[ -e "$destination" || -L "$destination" ]]; then
        printf '保存済み: %s\n' "$destination"
        return 0
    fi
    if [[ ! -f "$source" ]]; then
        printf '元動画が見つかりません: %s\n' "$source" >&2
        return 1
    fi
    if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then
        printf '動画の分割には ffmpeg と ffprobe が必要です。\n' >&2
        return 1
    fi
    duration=$(ffprobe -v error -show_entries format=duration \
        -of default=noprint_wrappers=1:nokey=1 "$source") || return 1
    if ! LC_ALL=C awk -v duration="$duration" -v end="$end" \
        'BEGIN { exit !(duration ~ /^[0-9]+([.][0-9]+)?$/ && end <= duration + 0) }'; then
        printf '%s: 終了時刻 %s が元動画の長さ（%s 秒）を超えているか、長さを取得できません。\n' \
            "$name" "$end_time" "$duration" >&2
        return 1
    fi
    temporary=$(mktemp "$movie_dir/.clip.XXXXXXXX.mp4") || return 1
    trap 'rm -f -- "$temporary"' EXIT
    printf '切り出し: %s (%s–%s)\n' "$name" "$start_time" "$end_time"
    ffmpeg -nostdin -hide_banner -loglevel error -y -ss "$start" -i "$source" \
        -t "$((end - start))" -map 0:v:0 -map '0:a:0?' -c:v libx264 -c:a aac \
        -movflags +faststart "$temporary" || return 1
    ln -T -- "$temporary" "$destination"
)

status=0
count=0
while IFS='|' read -r name url <&3; do
    [[ -z "$name" && -z "$url" || "$name" == \#* ]] && continue
    ((count += 1))
    if [[ -z "$name" || "$name" == */* || -z "$url" ]]; then
        printf '保存名（拡張子なし）|URL の形式で指定してください: %s|%s\n' "$name" "$url" >&2
        status=1
        continue
    fi
    if [[ -f "$movie_dir/$name.mp4" ]]; then
        printf '保存済み: %s\n' "$movie_dir/$name.mp4"
        continue
    fi
    if [[ ! -x "$yt_dlp" ]]; then
        printf 'yt-dlp が見つかりません: %s\n' "$yt_dlp" >&2
        status=1
        break
    fi
    output_name=${name//%/%%}
    if ! "$yt_dlp" --no-playlist -t mp4 -P "$movie_dir" \
            -o "${output_name}.%(ext)s" -- "$url" </dev/null; then
        status=1
    fi
done 3<<'VIDEOS'
# 保存名（拡張子なし）|URL の形式で、VIDEOS の直前に1行ずつ追加してください。
# ライブ全編|https://www.youtube.com/watch?v=VIDEO_ID
# ストイック_神っぽいな|https://youtu.be/xRqw3wKIg_A?si=O7TYUsRzj4B0DPVv
Nth_Power_1|https://www.youtube.com/watch?v=tsqZ5a3t6YU
VIDEOS

while IFS='|' read -r name start end source <&3; do
    [[ -z "$name" && -z "$start" && -z "$end" && -z "$source" || "$name" == \#* ]] && continue
    ((count += 1))
    split_clip "$name" "$start" "$end" "$source" || status=1
done 3<<'CLIPS'
# 曲名|開始時刻|終了時刻|元動画名 の形式で、CLIPS の直前に1曲ずつ追加してください。
# 時刻は元動画の先頭を 00:00:00 とし、元動画名は movie/ 内のファイル名から .mp4 を除いた名前です。
# 曲名と元動画名には別の名前を付けてください。
# 曲A|00:01:20|00:05:42|ライブ全編
# 曲B|00:06:10|00:09:53|ライブ全編
Nth1_01_Reach Out|00:01:27|00:07:55|Nth_Power_1
Nth1_02_Thirsty|00:07:55|00:13:24|Nth_Power_1
Nth1_03_Spirits|00:13:24|00:25:57|Nth_Power_1
Nth1_04_Could It Be_前半|00:27:46|00:35:26|Nth_Power_1
Nth1_05_Tell Me If You Still Care|00:35:26|00:37:52|Nth_Power_1
Nth1_06_Could It Be_再開|00:37:52|00:42:04|Nth_Power_1
Nth1_07_A New Day|00:43:24|00:55:02|Nth_Power_1
Nth1_08_100 Milly|00:55:41|01:04:03|Nth_Power_1
Nth1_09_Shining Star_前半|01:04:24|01:12:44|Nth_Power_1
Nth1_10_Mighty Mighty|01:12:44|01:15:29|Nth_Power_1
Nth1_11_Shining Star_再開|01:15:29|01:19:58|Nth_Power_1
CLIPS

if (( count == 0 )); then
    printf 'download.sh の VIDEOS の直前に動画を、CLIPS の直前に切り出す曲を追加してください。\n'
fi
exit "$status"
