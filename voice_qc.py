"""Review aligned narration lines and optionally soften approved breaths."""
import argparse
import array
import csv
import difflib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import unicodedata
import wave

RATE = 44100


def clean(text):
    return "".join(c for c in unicodedata.normalize("NFC", text).casefold()
                   if c.isalnum())


def rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != fields:
            raise ValueError("TSV header: " + "\t".join(fields))
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Invalid TSV line {reader.line_num}")
            yield row


def intervals(path, fields, duration):
    previous = 0
    for row in rows(path, fields):
        start, end = float(row["start"]), float(row["end"])
        if not previous <= start < end <= duration:
            raise ValueError(f"Invalid interval {start}–{end}, duration {duration}")
        previous = end
        yield start, end, row


def check_lines(path, duration):
    results = []
    for start, end, row in intervals(path, ["start", "end", "script", "spoken", "asr"], duration):
        expected = clean(row["spoken"].strip() or row["script"])
        actual = clean(row["asr"])
        if not expected or not clean(row["script"]):
            raise ValueError("Empty script or reading")
        flags = []
        if not actual:
            flags.append("전사 없음 또는 문장 누락")
        elif expected != actual:
            if not actual.endswith(expected[-3:]):
                flags.append("끝말 확인")
            for tag, a, b, c, d in difflib.SequenceMatcher(
                    None, expected, actual, autojunk=False).get_opcodes():
                if tag != "equal":
                    flags.append(f"대조 [{expected[a:b]}] → [{actual[c:d]}]")
        results.append(dict(start=start, end=end, cps=round(len(expected)/(end-start), 2),
                            characters=len(expected), flags=flags))
    if not results:
        raise ValueError("No lines supplied")
    rates = [r["cps"] for r in results if r["characters"] >= 8]
    if len(rates) >= 3:
        median = statistics.median(rates)
        for r in results:
            if r["characters"] >= 8 and not median*.70 <= r["cps"] <= median*1.30:
                r["flags"].append(f"속도 확인 (중앙값 {median}자/초)")
    return results


def waveform(samples):
    # A short energy island between quiet regions is a listening cue only.
    step = RATE // 50
    active = []
    for i in range(0, len(samples), step):
        block = samples[i:i+step]
        active.append(sum(x*x for x in block) > len(block)*(32768*10**(-45/20))**2)
    spans = []
    start = None
    for i, state in enumerate(active + [False]):
        if state and start is None:
            start = i
        elif not state and start is not None:
            spans.append((start, i))
            start = None
    events = []
    for j, (a, b) in enumerate(spans):
        left = spans[j-1][1] if j else 0
        right = spans[j+1][0] if j+1 < len(spans) else len(active)
        if b-a <= 10 and min(a-left, right-b) >= 4:
            events.append(f"{a/50:.2f}–{b/50:.2f}초 짧은 소리 확인")
        if j and a-left >= 40:
            events.append(f"{left/50:.2f}–{a/50:.2f}초 긴 쉼 확인")
    if not spans:
        events.append("기준 이상 소리 없음")
    elif len(active)-spans[-1][1] < 3:
        events.append("파일 끝 여백 60ms 미만 추정, 마지막 음절 확인")
    return events


def soften(samples, path, output):
    edits = []
    for start, end, row in intervals(path, ["start", "end", "db"], len(samples)/RATE):
        db = float(row["db"])
        if not -12 <= db < 0 or end-start < .04:
            raise ValueError("Use -12 <= db < 0 and intervals >= 40 ms")
        a, b = round(start*RATE), round(end*RATE)
        ramp = round(.015*RATE)
        for i in range(a, b):
            weight = min(1, (i-a)/ramp, (b-1-i)/ramp)
            samples[i] = round(samples[i]*(1+(10**(db/20)-1)*weight))
        edits.append(dict(start=start, end=end, db=db))
    if not edits:
        raise ValueError("No edits supplied")
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(output), "wb") as dest:
        dest.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        dest.writeframes(samples.tobytes())
    return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lines", type=Path)
    parser.add_argument("--breaths", type=Path)
    args = parser.parse_args()
    src = args.audio.resolve(strict=True)
    channels = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams",
        "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", str(src)])
    if int(channels.strip()) != 1:
        raise ValueError("Use a mono narration stem")
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-xerror",
        "-i", str(src), "-map", "0:a:0", "-ar", str(RATE), "-f", "s16le", "-"])
    samples = array.array("h", pcm)
    del pcm
    if sys.byteorder != "little":
        samples.byteswap()
    if not samples:
        raise ValueError("Empty audio")
    duration = len(samples)/RATE
    lines = check_lines(args.lines, duration) if args.lines else []
    events = waveform(samples)
    out = args.folder
    out.mkdir(parents=True, exist_ok=False)
    edits = soften(samples, args.breaths, out/"preview.wav") if args.breaths else []
    report = dict(seconds=duration, lines=lines, events=events, edits=edits,
                  status="needs_listening")
    (out/"voice.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                  encoding="utf8")
    summary = [f"원본 {duration:.3f}초 | 직접 청취 필요 | 감쇠 {len(edits)}건"]
    if not lines:
        summary.append("대본·전사·속도 미검사")
    for r in lines:
        summary.append(f"{r['start']:.2f}–{r['end']:.2f}초 {r['cps']}자/초 "
                       + " / ".join(r["flags"]))
    (out/"voice.txt").write_text("\n".join(summary+events), encoding="utf8")


if __name__ == "__main__":
    main()
