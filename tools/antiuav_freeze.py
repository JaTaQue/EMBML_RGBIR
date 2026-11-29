"""Step 1: freeze the Anti-UAV source. Hashes every raw file and records versions.

    python tools/antiuav_freeze.py [--data <data folder>] [--workers 6]

Writes <data>/anti-uav/prep/freeze.yaml: sha256 of every file under anti-uav/raw, file counts and sizes,
the versions that affect decoding and output (Python, OpenCV and its FFmpeg build, numpy, ffmpeg binary),
the stream facts of every video's two mp4 (size, fps, frame count from OpenCV, which can differ from the json),
the licence note and what the reproducibility check compares. Run once; a repeat gives the same hashes.
"""

import argparse
import hashlib
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from common import data_dir
from antiuav_lib import list_videos


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return str(p), h.hexdigest()


def stream(p):
    c = cv2.VideoCapture(str(p))
    r = (int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), round(c.get(cv2.CAP_PROP_FPS), 3),
         int(c.get(cv2.CAP_PROP_FRAME_COUNT)))
    c.release()
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    data = data_dir(a.data)
    raw = data / "anti-uav" / "raw"
    files = sorted(f for f in raw.rglob("*") if f.is_file())
    with Pool(a.workers) as pool:
        hashes = dict(pool.imap(sha, files, chunksize=8))
    ff = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    ffp = subprocess.run(["ffprobe", "-version"], capture_output=True, text=True).stdout.splitlines()[0]
    build = [l.strip() for l in cv2.getBuildInformation().splitlines() if "FFMPEG" in l or "avcodec" in l or "avformat" in l]
    out = ["# Anti-UAV source freeze (tools/antiuav_freeze.py)",
           "source: Anti-UAV300 (Anti-UAV RGBT), raw folder anti-uav/raw as received, files dated 2021-04-29",
           "licence: not found in the raw folder (no LICENSE or README file there). NOT checked online. Research use is assumed, not verified",
           f"files: {len(files)}", f"bytes: {sum(f.stat().st_size for f in files)}",
           "videos_per_official_split: " + str({s: sum(1 for x in list_videos(data) if x[0] == s) for s in ('train', 'val', 'test')}),
           "labels: per video infrared.json and visible.json (exist, gt_rect x y w h); label_new/{train,val,test}.json = challenge tags",
           f"python: {sys.version.split()[0]}", f"opencv: {cv2.__version__}", f"numpy: {np.__version__}",
           f"ffmpeg_binary: {ff}", f"ffprobe_binary: {ffp}", "opencv_build_video_lines:"] + [f"  - {b}" for b in build]
    out += ["reproducibility_compare: sha256 of every output PNG and label file when two or more videos are converted again into a scratch folder with the same tools/antiuav_convert.py (decoding is OpenCV, same machine and versions; not pixel differences unless the hashes differ, then the number of differing pixels is reported)",
            "streams: # video, ir (w h fps frames), rgb (w h fps frames)"]
    for sp, v, d in list_videos(data):
        out.append(f"  {v}: [{sp}, {list(stream(d / 'infrared.mp4'))}, {list(stream(d / 'visible.mp4'))}]")
    out.append("raw_sha256:")
    for f, h in hashes.items():
        out.append(f"  {Path(f).relative_to(raw)}: {h}")
    dst = data / "anti-uav" / "prep" / "freeze.yaml"
    dst.write_text("\n".join(out) + "\n")
    print(f"{len(files)} files hashed -> {dst}")


if __name__ == "__main__":
    main()
