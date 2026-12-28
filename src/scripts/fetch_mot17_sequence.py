"""Fetch one MOT17 training sequence for the leak + identity protocol, without downloading the whole 5.5 GB zip.

MOT17 (motchallenge.net) is published under CC BY-NC-SA 3.0: non-commercial use, credit the authors
(Milan et al. 2016, Dendorfer et al. 2021), share adaptations under the same licence.

Usage (needs `pip install remotezip`):
    python fetch_mot17_sequence.py MOT17-09 <dataset dir>
Writes <dataset dir>/videos/<seq>.mp4 and <dataset dir>/gt/<seq>.txt (MOT format, people only, frames from 1).
"""
import configparser
import os
import sys

import cv2
from remotezip import RemoteZip

URL = "https://motchallenge.net/data/MOT17.zip"
# MOT17 classes that are people: 1 pedestrian, 2 person on vehicle, 7 static person
PERSON_CLASSES = {1, 2, 7}


def main(seq: str, out: str, variant: str = "FRCNN"):
    name = f"{seq}-{variant}"  # the three variants share images and ground truth
    os.makedirs(os.path.join(out, "videos"), exist_ok=True)
    os.makedirs(os.path.join(out, "gt"), exist_ok=True)
    os.makedirs(os.path.join(out, "frames", seq), exist_ok=True)
    with RemoteZip(URL) as z:
        members = [m for m in z.namelist() if f"/train/{name}/" in m and not m.endswith("/")]
        if not members:
            raise SystemExit(f"{name} not found in the training set")
        info = configparser.ConfigParser()
        info.read_string(z.read(next(m for m in members if m.endswith("seqinfo.ini"))).decode())
        fps = float(info["Sequence"]["frameRate"])
        gt_lines = z.read(next(m for m in members if m.endswith("gt/gt.txt"))).decode().splitlines()
        images = sorted(m for m in members if "/img1/" in m and m.endswith(".jpg"))
        print(f"{name}: {len(images)} frames at {fps} fps")
        for k, m in enumerate(images):
            target = os.path.join(out, "frames", seq, os.path.basename(m))
            if not os.path.exists(target):
                with open(target, "wb") as fh:
                    fh.write(z.read(m))
            if k % 100 == 0:
                print(f"  {k}/{len(images)}", flush=True)

    rows = []
    for ln in gt_lines:
        p = ln.split(",")
        frame, tid, x, y, w, h, considered, cls = p[:8]
        if int(considered) == 1 and int(cls) in PERSON_CLASSES:
            rows.append(f"{frame},{tid},{x},{y},{w},{h}")
    with open(os.path.join(out, "gt", f"{seq}.txt"), "w") as fh:
        fh.write("\n".join(rows) + "\n")

    frames = sorted(os.listdir(os.path.join(out, "frames", seq)))
    first = cv2.imread(os.path.join(out, "frames", seq, frames[0]))
    h, w = first.shape[:2]
    video = cv2.VideoWriter(os.path.join(out, "videos", f"{seq}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        video.write(cv2.imread(os.path.join(out, "frames", seq, f)))
    video.release()
    print(f"written {seq}.mp4 ({len(frames)} frames, {w}x{h}) and gt/{seq}.txt ({len(rows)} person boxes)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
