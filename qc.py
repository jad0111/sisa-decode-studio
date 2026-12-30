"""Local short-clip inspection. Requires ffmpeg and ffprobe."""
import argparse
import json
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
    if not 0 < length <= 35:
        raise ValueError("Use a short clip of up to 35 seconds")
    out.mkdir(parents=True, exist_ok=False)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-xerror", "-i", src]
    filters = "blackdetect=d=0.25:pix_th=0.1,freezedetect=n=-50dB:d=1"
    scan = run(*cmd, "-vf", filters,
               *(["-af", "silencedetect=n=-45dB:d=0.4"] if audio else ["-an"]),
               "-f", "null", "-")
    events = [line.split("] ")[-1] for line in scan.stderr.splitlines()
              if re.search(r"black_start|freeze_(start|end|duration)|silence_(start|end)", line)]
    # Sample sixteen frames, padding the tail of very short sources.
    sheet = (f"tpad=stop_mode=clone:stop_duration=3,fps=16/{length},"
             "scale=320:320:force_original_aspect_ratio=decrease,"
             "pad=320:320:(ow-iw)/2:(oh-ih)/2,tile=4x4")
    run(*cmd, "-vf", sheet, "-frames:v", "1", out / "sheet.jpg")
    if not (out / "sheet.jpg").is_file():
        raise RuntimeError("No contact sheet produced")
    report = dict(seconds=length, bytes=src.stat().st_size, audio=audio,
                  width=video["width"], height=video["height"],
                  fps=video["avg_frame_rate"], review=events, status="needs_review")
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("new_folder", type=Path)
    args = parser.parse_args()
    inspect(args.clip.resolve(), args.new_folder)
