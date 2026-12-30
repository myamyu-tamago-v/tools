#!/usr/bin/env python3
"""repair_clicks.py を動画・FLAC・長尺ファイルでも使えるようにするラッパー。

使い方（repair_clicks.py と同じフォルダに置く）:
    python repair_media.py input.mp4            # input_repaired.mp4 ができる
    python repair_media.py input.flac           # input_repaired.flac ができる
    python repair_media.py input.wav out.wav    # 出力名を指定
    python repair_media.py input.mp4 --dry-run  # 検出だけ表示

やること:
  1. ffmpeg で音声を取り出して WAV にする（24bit等はビット深度を保持）（映像は無劣化コピーのまま）
  2. repair_clicks.py（既定: AR方式・前後0.35ms、密集クラスタでも段差0.15超は修復）で段差だけ直す
  3. 元の形式に戻す（動画は映像コピー＋AAC 192k、FLACはFLACのまま）

長尺対策: 3分を超える音声は2分ごとに分割して処理する（前後2秒の
重なり付き）ので、30分級の収録でもメモリを圧迫しない。
ffmpeg / ffprobe が PATH にあることが前提。
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPAIR = HERE / "repair_clicks.py"
EVENT_RE = re.compile(
    r"^\s+(\d+):(\d\d\.\d\d)\s+最大段差 ([\d.]+)\s+段差 (\d+) 個(（密集.*)?$")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def run_checked(cmd, what):
    r = run(cmd)
    if r.returncode != 0:
        tail = "\n".join((r.stderr or r.stdout).strip().splitlines()[-5:])
        raise SystemExit(f"{what}に失敗しました:\n{tail}")
    return r


def probe(path):
    r = run_checked(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format",
         "-of", "json", str(path)], "ファイルの読み取り")
    info = json.loads(r.stdout)
    streams = info.get("streams", [])
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    if audio is None:
        raise SystemExit("音声ストリームが見つかりません")
    has_video = any(s["codec_type"] == "video" for s in streams)
    duration = float(info.get("format", {}).get("duration")
                     or audio.get("duration") or 0)
    codec = audio.get("codec_name", "")
    bits = int(audio.get("bits_per_raw_sample") or audio.get("bits_per_coded_sample") or 16)
    return has_video, duration, codec, bits


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:05.2f}"


def repair_wav(src_wav, dst_wav, duration, args, pcm="pcm_s16le"):
    """WAVを修復し、検出箇所（全体時刻）を表示する。"""
    events = []  # (全体時刻, 最大段差, 段差個数, 除外か)
    if duration <= args.chunk_seconds + 30:
        segments = [(0.0, duration, 0.0)]  # (中心開始, 中心終了, 切り出し開始)
    else:
        segments = []
        start = 0.0
        while start < duration:
            end = min(duration, start + args.chunk_seconds)
            segments.append((start, end, max(0.0, start - 2.0)))
            start = end

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pieces = []
        for i, (c_start, c_end, cut_start) in enumerate(segments):
            cut_end = min(duration, c_end + 2.0) if len(segments) > 1 else c_end
            chunk = td / f"chunk{i}.wav"
            fixed = td / f"chunk{i}_fixed.wav"
            if len(segments) == 1:
                chunk = src_wav
            else:
                run_checked(
                    ["ffmpeg", "-y", "-v", "error", "-ss", f"{cut_start:.3f}",
                     "-i", str(src_wav), "-t", f"{cut_end - cut_start:.3f}",
                     "-c:a", pcm, str(chunk)], "分割")
            cmd = [sys.executable, str(REPAIR), str(chunk), str(fixed),
                   "--threshold", str(args.threshold),
                   "--half-ms", str(args.half_ms)]
            if args.dry_run:
                cmd.append("--dry-run")
            r = run(cmd)
            if r.returncode != 0:
                raise SystemExit(f"修復に失敗しました:\n{r.stderr or r.stdout}")
            for line in r.stdout.splitlines():
                m = EVENT_RE.match(line)
                if not m:
                    continue
                t = cut_start + int(m.group(1)) * 60 + float(m.group(2))
                # 重なり部分の検出は、中心区間を受け持つ側でのみ数える
                if c_start - 0.001 <= t < c_end + 0.001 or len(segments) == 1:
                    events.append((t, float(m.group(3)), int(m.group(4)),
                                   bool(m.group(5))))
            if args.dry_run:
                continue
            piece = td / f"piece{i}.wav"
            if len(segments) == 1:
                piece = fixed
            else:
                run_checked(
                    ["ffmpeg", "-y", "-v", "error",
                     "-ss", f"{c_start - cut_start:.3f}", "-i", str(fixed),
                     "-t", f"{c_end - c_start:.3f}",
                     "-c:a", pcm, str(piece)], "切り戻し")
            pieces.append(piece)

        real = [e for e in events if not e[3]]
        print(f"検出: {len(real)} か所")
        for t, peak, n, skipped in sorted(events):
            note = "（密集のため歯擦音とみなして除外）" if skipped else ""
            print(f"  {fmt(t)}  最大段差 {peak:.3f}  段差 {n} 個{note}")

        if args.dry_run:
            return
        if len(pieces) == 1:
            shutil.copyfile(pieces[0], dst_wav)
        else:
            listing = td / "list.txt"
            listing.write_text(
                "".join(f"file '{p}'\n" for p in pieces), encoding="utf-8")
            run_checked(
                ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                 "-i", str(listing), "-c:a", pcm, str(dst_wav)],
                "結合")


def main():
    p = argparse.ArgumentParser(
        description="動画・FLAC・長尺でも段差ノイズだけ直す")
    p.add_argument("input")
    p.add_argument("output", nargs="?")
    p.add_argument("--dry-run", action="store_true", help="検出だけ表示")
    p.add_argument("--threshold", type=float, default=0.075)
    p.add_argument("--half-ms", type=float, default=0.35)
    p.add_argument("--chunk-seconds", type=float, default=120.0,
                   help="長尺を分割する単位（既定 120秒）")
    args = p.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} が見つかりません。PATH を確認してください")
    if not REPAIR.exists():
        raise SystemExit("repair_clicks.py を同じフォルダに置いてください")

    src = Path(args.input)
    if not src.exists():
        raise SystemExit(f"ファイルがありません: {src}")
    dst = Path(args.output) if args.output else src.with_name(
        f"{src.stem}_repaired{src.suffix}")
    if dst.resolve() == src.resolve():
        raise SystemExit("入力と同じファイルには書き出せません")

    has_video, duration, codec, bits = probe(src)
    print(f"ファイル: {src}  長さ {fmt(duration)}"
          f"{'  映像あり' if has_video else ''}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw_wav = td / "audio.wav"
        fixed_wav = td / "audio_fixed.wav"
        pcm = codec if codec in ("pcm_s16le", "pcm_s24le", "pcm_s32le") else (
            "pcm_s24le" if bits > 16 else "pcm_s16le")
        run_checked(
            ["ffmpeg", "-y", "-v", "error", "-i", str(src),
             "-map", "0:a:0", "-c:a", pcm, str(raw_wav)],
            "音声の取り出し")
        repair_wav(raw_wav, fixed_wav, duration, args, pcm)
        if args.dry_run:
            return

        ext = dst.suffix.lower()
        if has_video:
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src),
                   "-i", str(fixed_wav), "-map", "0:v", "-map", "1:a",
                   "-map_metadata", "0", "-c:v", "copy",
                   "-c:a", "aac", "-b:a", "192k", str(dst)]
        elif ext == ".flac":
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(fixed_wav),
                   "-c:a", "flac", "-sample_fmt",
                   "s32" if bits > 16 else "s16", str(dst)]
        elif ext == ".mp3":
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(fixed_wav),
                   "-c:a", "libmp3lame", "-b:a", "192k", str(dst)]
        elif ext in (".m4a", ".aac"):
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(fixed_wav),
                   "-c:a", "aac", "-b:a", "192k", str(dst)]
        elif ext == ".ogg":
            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(fixed_wav),
                   "-c:a", "libvorbis", "-q:a", "6", str(dst)]
        else:  # .wav など
            if ext != ".wav":
                dst = dst.with_suffix(".wav")
            cmd = None
            shutil.copyfile(fixed_wav, dst)
        if cmd:
            run_checked(cmd, "書き出し")
    print(f"完了 → {dst}")


if __name__ == "__main__":
    main()
