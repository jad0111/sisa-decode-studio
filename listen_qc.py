"""Flag listening candidates in a local narration or rendered video. No edits."""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
HOP = 160  # 10 ms


def decode(path):
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
         "-map", "0:a:0", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        check=True, stdout=subprocess.PIPE)
    x = np.frombuffer(result.stdout, dtype="<f4")
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Missing or invalid audio")
    return x


def true_peak(path):
    # Measure the original stream, not the mono analysis copy.
    log = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
         "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=verbose",
         "-f", "null", "-"], capture_output=True, text=True, check=True).stderr
    peak = re.search(r"True peak:\s*Peak:\s*([-+0-9.]+) dBFS", log)
    return float(peak[1]) if peak else None


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def features(x):
    # 20 ms spectral windows, 10 ms energy bins. Batch FFT to limit memory.
    n = (len(x)+HOP-1)//HOP
    pad = np.pad(x, (0, (n+1)*HOP-len(x)))
    rms = 10*np.log10(1e-12 + np.mean(pad[:-HOP].reshape(n, HOP)**2, axis=1))
    frames = np.lib.stride_tricks.sliding_window_view(pad, 2*HOP)[::HOP]
    bands = np.empty((n, 32), dtype=np.float32)
    for i in range(0, n, 2048):
        spec = np.abs(np.fft.rfft(frames[i:i+2048]*np.hanning(2*HOP), axis=1))[:, 1:]
        bands[i:i+len(spec)] = spec.reshape(-1, 32, 5).sum(axis=2)
    flat = np.exp(np.mean(np.log(bands+1e-8), axis=1))/(bands.mean(axis=1)+1e-8)
    return rms, bands/(np.linalg.norm(bands, axis=1, keepdims=True)+1e-8), flat


def candidates(x):
    db, bands, flat = features(x)
    found = []
    def add(a, b, reason):
        found.append((int(a), int(b), reason))

    active = db > -42
    for a, b in runs(~active):
        if a and b < len(db) and b-a < 2:
            active[a:b] = True
    spans = runs(active)
    for j, (a, b) in enumerate(spans):
        if 5 <= b-a <= 30:
            gap = spans[j+1, 0]-b if j+1 < len(spans) else None
            add(a, b, "짧은 끝소리" if gap is None else
                ("짧은 선행음" if gap < 15 else "고립된 짧은 소리"))

    # Flag near-repeated changing spectra even without intervening silence.
    for lag in range(6, min(31, len(db)//2+1)):
        same = (bands[:-lag]*bands[lag:]).sum(axis=1)
        same[(db[:-lag] < -42) | (db[lag:] < -42)] = 0
        score = np.convolve(same, np.ones(lag)/lag, "valid")
        for a, b in runs(score > .965):
            k = a + np.argmax(score[a:b])
            if np.linalg.norm(bands[k:k+lag].std(axis=0)) > .32:
                add(k, k+2*lag, "연속 반복 의심")

    flux = np.r_[0., np.linalg.norm(np.diff(bands, axis=0), axis=1)]
    for i in range(30, len(db)-4, 2):
        prior = slice(i-30, i)
        now = slice(i, i+4)
        if db[now].min() < -42 or active[prior].sum() < 18:
            continue
        baseline = np.median(flat[prior][db[prior] > -42])
        if flat[now].mean() > baseline+.28 and flux[now].max() > .40:
            add(i, i+4, "음색 급변 의심")
    for a, b in runs((db[1:] > -42) & (db[:-1] > -42) &
                     (np.abs(np.diff(db)) >= 12)):
        add(a, b+1, "음량 급변")

    merged = []
    for a, b, reason in sorted(found):
        if merged and a <= merged[-1][1]+5:
            merged[-1][1] = max(merged[-1][1], b)
            merged[-1][2].add(reason)
        else:
            merged.append([a, b, {reason}])
    return [dict(start=a/100, end=min(b/100, len(x)/SR), reasons=sorted(reasons))
            for a, b, reasons in merged]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--clips", type=int, default=0, choices=range(0, 21))
    args = parser.parse_args()
    src = args.source.resolve(strict=True)
    x = decode(src)
    events = candidates(x)
    peak = true_peak(src)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status="needs_listening", seconds=len(x)/SR, true_peak_dbtp=peak,
                  events=events)
    lines = ["청취 후보이며 합격 판정이 아닙니다.",
             "True Peak 측정값 없음" if peak is None else
             f"True Peak {peak:.1f} dBTP" + (" · 여유 확인" if peak > -1 else "")]
    for i, event in enumerate(events, 1):
        a, b = event['start'], event['end']
        lines.append(f"{i:03d} {a:.2f}–{b:.2f}초 " + ", ".join(event['reasons']))
        if i <= args.clips:
            start = max(0, a-.75)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(src),
                            "-map", "0:a:0", "-ss", str(start), "-t", str(b+.75-start),
                            "-c:a", "pcm_s24le", str(out/f"{i:03d}.wav")], check=True)
    (out/"listen.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    (out/"listen.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
