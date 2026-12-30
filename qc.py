"""Local video inspection. Requires ffmpeg and ffprobe."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess

def run(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True)

def inspect(src, out):
    meta = json.loads(run("ffprobe", "-v", "error", "-show_streams",
                          "-show_format", "-of", "json", src).stdout)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    audio = any(s["codec_type"] == "audio" for s in meta["streams"])
    length = float(meta["format"]["duration"])
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Invalid duration")
    out.mkdir(parents=True, exist_ok=False)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-xerror", "-i", src, "-map", "0:v:0"]
    filters = "blackdetect=d=0.25:pix_th=0.1,freezedetect=n=-50dB:d=1"
    filters += ",scale=160:90,format=yuv420p,signalstats,metadata=print:key=lavfi.signalstats.YDIF"
    sound = ("silencedetect=n=-45dB:d=0.4,aresample=16000,asetnsamples=n=3200:p=0,"
             "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level")
    scan = run(*cmd, "-vf", filters,
               *(["-map", "0:a:0", "-af", sound] if audio else ["-an"]),
               "-f", "null", "-")
    events = [line.split("] ")[-1] for line in scan.stderr.splitlines()
              if re.search(r"black_start|freeze_(start|end|duration)|silence_(start|end)", line)]
    previous = None
    recent = []
    last = -1
    clock = {}
    for line in scan.stderr.splitlines():
        key = line.split("]")[0]
        match = re.search(r"pts_time:([0-9.e+-]+)", line)
        if match:
            clock[key] = float(match[1])
        if key not in clock:
            continue
        t = clock[key]
        if "lavfi.signalstats.YDIF=" in line:
            delta = float(line.rsplit("=", 1)[1])
            recent = (recent + [delta])[-5:]
            if delta >= 25:
                events.append(f"화면 급변 {t:.3f}초")
            elif (len(recent) == 5 and t-last >= 1 and min(recent[::2]) > 6
                  and max(recent[1::2]) < min(recent[::2])/3):
                events.append(f"떨림 의심 {t:.3f}초")
                last = t
        if "lavfi.astats.Overall.RMS_level=" in line:
            level = float(line.rsplit("=", 1)[1])
            if previous is not None and min(previous, level) >= -45 and abs(level-previous) >= 12:
                events.append(f"음량 급변 {t:.3f}초 ({level-previous:+.1f} dB)")
            previous = level

    pages = math.ceil(length / 35)
    sheet = (f"tpad=stop_mode=clone:stop_duration=3,fps={16*pages}/{length},"
             "scale=320:320:force_original_aspect_ratio=decrease,"
             "pad=320:320:(ow-iw)/2:(oh-ih)/2,tile=4x4")
    target = "sheet.jpg" if pages == 1 else "sheet_%03d.jpg"
    run(*cmd, "-vf", sheet, "-frames:v", str(pages), out / target)
    if len(list(out.glob("sheet*.jpg"))) != pages:
        raise RuntimeError("Incomplete contact sheets; check stream duration")
    summary = [f"검토 대기 | {length:.2f}초 | 시트 {pages}장 | 장당 {length/pages:.2f}초",
               "오디오 트랙 " + ("있음" if audio else "없음"),
               "표시된 구간은 오류 후보입니다. 전체 재생과 청취가 필요합니다."]
    labels = {"black": "암전", "freeze": "정지", "silence": "무음",
              "_start": " 시작", "_end": " 종료", "_duration": " 길이"}
    for event in events:
        event = event.replace("lavfi.freezedetect.", "")
        for term, label in labels.items():
            event = event.replace(term, label)
        summary.append(event)
    (out / "summary.txt").write_text("\n".join(summary), encoding="utf8")
    report = dict(pages=pages, seconds=length, bytes=src.stat().st_size, audio=audio,
                  width=video["width"], height=video["height"],
                  fps=video["avg_frame_rate"], review=events, status="needs_review")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("new_folder", type=Path)
    args = parser.parse_args()
    inspect(args.clip.resolve(), args.new_folder)
