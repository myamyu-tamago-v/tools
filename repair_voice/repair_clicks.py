#!/usr/bin/env python3
"""配信ノイズ「ザッ」（波形段差）の検出箇所だけを補間で直すスクリプト。

使い方:
    python repair_clicks.py input.wav output.wav
    python repair_clicks.py input.wav output.wav --dry-run   # 検出だけ表示

16/24/32bit WAV に対応。標準ライブラリのみで動く。
チャンネル数・サンプルレートはそのまま保持する。

判定基準（count_clicks.py と同じ、2026-12-15 の実録音で検証済み）:
  - サンプル間段差の最大値が 0.075 超
  - かつ前後20ms以内に段差 0.045 超が2つ以上ある（単発の歯擦音を除外）
  - 50ms以内の段差は1か所としてまとめる
  - 段差が40個を超える密集クラスタは歯擦音とみなして直さない。
    ただし最大段差0.15超の大きな段差だけは、密集の中でも直す
    （開始直後の大きなノイズが密集扱いで素通りしたため、2026-12-30追加）

修復方法（既定 --method ar）:
  検出箇所の各段差の前後0.35msだけを置き換える。周囲60msの声から
  自己回帰（AR）モデルを推定し、前向き予測と後ろ向き予測を
  クロスフェードしてつなぐので、高音成分が残ってこもりにくい。
  --method hermite で単純な3次エルミート補間にもできる。
  全体には処理をかけないので、声への影響は検出箇所の数ミリ秒だけ。

注意: 絶対値しきい値なので、録音レベルが普段と大きく違う場合は
--threshold で調整すること（既定 0.075）。
"""

import argparse
import struct
import sys
import wave
from array import array


def load_wav(path):
    with wave.open(path, "rb") as w:
        ch = w.getnchannels()
        width = w.getsampwidth()
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
    if width not in (2, 3, 4):
        raise SystemExit(f"16/24/32bit WAV 専用です（このファイルは {width * 8}bit）")
    scale = float(1 << (width * 8 - 1))
    vals = [int.from_bytes(frames[i:i+width], "little", signed=True) / scale
            for i in range(0, len(frames), width)]
    chans = [vals[c::ch] for c in range(ch)]
    return chans, sr, width


def save_wav(path, chans, sr, width=2):
    ch = len(chans)
    n = len(chans[0])
    scale = float(1 << (width * 8 - 1))
    lo, hi = -int(scale), int(scale) - 1
    out = bytearray()
    for i in range(n):
        for c in range(ch):
            v = max(lo, min(hi, round(chans[c][i] * scale)))
            out += v.to_bytes(width, "little", signed=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(width)
        w.setframerate(sr)
        w.writeframes(bytes(out))


def find_events(chans, sr, threshold):
    """全チャンネルを通じた段差の最大値でイベントを検出する。"""
    n = len(chans[0])
    diffs = [0.0] * (n - 1)
    for x in chans:
        for i in range(n - 1):
            d = abs(x[i + 1] - x[i])
            if d > diffs[i]:
                diffs[i] = d
    strong = [i for i, d in enumerate(diffs) if d > threshold * 0.6]
    clusters = []
    for i in strong:
        if clusters and i - clusters[-1][-1] < sr * 0.05:
            clusters[-1].append(i)
        else:
            clusters.append([i])

    events, skipped = [], []
    for c in clusters:
        peak = max(diffs[i] for i in c)
        near = [i for i in c if abs(i - c[0]) <= sr * 0.02]
        if peak > threshold and len(near) >= 2:
            if len(c) > 40:
                big = [i for i in c if diffs[i] > 0.15]
                if big:
                    events.append((big, peak))  # 密集でも大きな段差だけ直す
                else:
                    skipped.append((c, peak))  # 密集＝歯擦音の可能性
            else:
                events.append((c, peak))
    return events, skipped


def ar_coeffs(seg, order=32):
    """自己相関法＋Levinson法でAR係数を推定する。"""
    n = len(seg)
    if n <= order:
        return [0.0] * order
    mean = sum(seg) / n
    seg = [v - mean for v in seg]
    r = [sum(seg[i] * seg[i + lag] for i in range(n - lag))
         for lag in range(order + 1)]
    a = [0.0] * order
    e = r[0]
    if e <= 0:
        return a
    for i in range(order):
        acc = r[i + 1] - sum(a[j] * r[i - j] for j in range(i))
        k = acc / e
        a_new = a[:]
        a_new[i] = k
        for j in range(i):
            a_new[j] = a[j] - k * a[i - 1 - j]
        a = a_new
        e *= 1 - k * k
        if e <= 0:
            break
    return a


def repair_ar(chans, sr, events, half_ms=0.5, order=32):
    """各段差の前後 half_ms をAR予測のクロスフェードで置き換える。"""
    half = max(1, int(sr * half_ms / 1000))
    ctx = int(sr * 0.06)
    changed = 0
    for cluster, _peak in events:
        spans = []
        for i in cluster:
            a, b = i - half, i + 1 + half
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        for x in chans:
            lo = max(0, cluster[0] - ctx)
            hi = min(len(x), cluster[-1] + ctx)
            seg = x[lo:max(lo, cluster[0] - half)] + x[min(hi, cluster[-1] + half):hi]
            coef = ar_coeffs(seg, order)
            orig = x[:]
            for a, b in spans:
                aa = max(a, order)
                bb = min(b, len(x) - order)
                if bb <= aa:
                    continue
                n = bb - aa
                fwd = []
                hist = orig[aa - order:aa]
                for _ in range(n):
                    v = sum(coef[j] * hist[-1 - j] for j in range(order))
                    fwd.append(v)
                    hist.append(v)
                bwd = [0.0] * n
                hist = orig[bb:bb + order][::-1]
                for k in range(n):
                    v = sum(coef[j] * hist[-1 - j] for j in range(order))
                    bwd[n - 1 - k] = v
                    hist.append(v)
                for k in range(n):
                    t = (k + 1) / (n + 1)
                    x[aa + k] = fwd[k] * (1 - t) + bwd[k] * t
        changed += sum(b - a for a, b in spans)
    return changed / sr * 1000


def repair(chans, sr, events, half_ms=0.5):
    """各段差の前後 half_ms を3次エルミート補間で置き換える。"""
    half = max(1, int(sr * half_ms / 1000))
    changed = 0
    for cluster, _peak in events:
        spans = []
        for i in cluster:
            a, b = i - half, i + 1 + half
            if spans and a <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        for a, b in spans:
            for x in chans:
                aa = max(a, 2)
                bb = min(b, len(x) - 2)
                if bb <= aa:
                    continue
                x0, x1 = x[aa - 1], x[bb]
                m0 = x[aa - 1] - x[aa - 2]
                m1 = x[bb + 1] - x[bb]
                span = bb - (aa - 1)
                for k in range(aa, bb):
                    t = (k - (aa - 1)) / span
                    t2, t3 = t * t, t * t * t
                    x[k] = (
                        (2 * t3 - 3 * t2 + 1) * x0
                        + (t3 - 2 * t2 + t) * span * m0
                        + (-2 * t3 + 3 * t2) * x1
                        + (t3 - t2) * span * m1
                    )
            changed += b - a
    return changed / sr * 1000  # 置き換えた合計ミリ秒


def fmt(t):
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:05.2f}"


def main():
    p = argparse.ArgumentParser(description="波形段差ノイズの検出箇所だけを補間で直す")
    p.add_argument("input")
    p.add_argument("output", nargs="?")
    p.add_argument("--dry-run", action="store_true", help="検出だけ表示して書き出さない")
    p.add_argument("--threshold", type=float, default=0.075,
                   help="段差のしきい値（既定 0.075）")
    p.add_argument("--half-ms", type=float, default=0.35,
                   help="各段差の前後何ミリ秒を置き換えるか（既定 0.35）")
    p.add_argument("--method", choices=["ar", "hermite"], default="ar",
                   help="修復方式（既定 ar）")
    args = p.parse_args()
    if not args.dry_run and not args.output:
        p.error("output を指定するか --dry-run を付けてください")

    chans, sr, width = load_wav(args.input)
    dur = len(chans[0]) / sr
    events, skipped = find_events(chans, sr, args.threshold)

    print(f"ファイル: {args.input}  長さ {fmt(dur)}  {sr}Hz  {len(chans)}ch")
    print(f"検出: {len(events)} か所")
    for c, peak in events:
        print(f"  {fmt(c[0] / sr)}  最大段差 {peak:.3f}  段差 {len(c)} 個")
    for c, peak in skipped:
        print(f"  {fmt(c[0] / sr)}  最大段差 {peak:.3f}  段差 {len(c)} 個"
              "（密集のため歯擦音とみなして除外）")

    if args.dry_run:
        return
    changed_ms = (repair_ar if args.method == "ar" else repair)(
        chans, sr, events, args.half_ms)
    save_wav(args.output, chans, sr, width)
    print(f"修復: 合計 {changed_ms:.1f}ms 分を補間で置き換え → {args.output}")


if __name__ == "__main__":
    main()
