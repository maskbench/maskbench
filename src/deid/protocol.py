"""Runs the leak + identity protocol from the `leak_identity` section of a MaskBench config.

Writes <output>/leak-identity/<name>/results.json (all numbers and frame indices) and report.md (tables).
"""
import json
import os
import time
from typing import Dict, List

import cv2
import numpy as np

from deid.cases import get_case
from deid.identity import identity_vs_ground_truth, load_mot, track_stats
from deid.keep_visible import score_keep_visible
from deid.leak import score_leaks
from deid.masks import boxes_from_labels, load_labels


def run_protocol(spec: Dict, output_root: str = "/output") -> Dict:
    name = spec.get("name", "leak-identity")
    leak_cfg = spec.get("leak", {})
    id_cfg = spec.get("identity", {})
    probe = spec.get("probe", {})
    out_dir = os.path.join(output_root, "leak-identity", name)
    os.makedirs(out_dir, exist_ok=True)

    results = {"name": name, "probe": probe, "leak_settings": leak_cfg, "identity_settings": id_cfg, "videos": {}}
    probe_cache = {}  # the same video can be listed more than once (for example under two cases)
    for video in spec["videos"]:
        path = video["video"]
        video_name = _entry_name(video, results["videos"])
        if path in probe_cache:
            poses, fps = probe_cache[path]
        else:
            print(f"[leak-identity] {video_name}: running the pose probe")
            t0 = time.time()
            poses, fps = run_pose_probe(path, probe)
            probe_cache[path] = (poses, fps)
            print(f"[leak-identity] {video_name}: {sum(len(p) for p in poses)} person-frames in {time.time() - t0:.0f} s")
        gt = load_mot(video["ground_truth"]) if video.get("ground_truth") else None
        case = get_case(video.get("case"))
        keep_ids = video.get("keep_visible", [])
        if case and case["keep_visible"] and not keep_ids:
            print(f"[leak-identity] {video_name}: case '{video['case']}' expects keep_visible IDs; "
                  "without them everyone is treated as someone to mask")
        if keep_ids and gt is None:
            raise ValueError(f"{video_name}: keep_visible needs ground_truth to know who is who")
        per_method = {}
        for method, m_spec in video["methods"].items():
            # a method is a path to its masks, or {masks: path, ids: false} when it does not track people
            if isinstance(m_spec, str):
                m_spec = {"masks": m_spec}
            labels = load_labels(m_spec["masks"])
            leaks = score_leaks(
                labels, poses,
                min_keypoint_confidence=leak_cfg.get("min_keypoint_confidence", 0.5),
                min_visible_keypoints=leak_cfg.get("min_visible_keypoints", 3),
                cover_threshold=leak_cfg.get("cover_threshold", 0.5),
                dilate_px=leak_cfg.get("dilate_px", 2),
            )
            ident = None
            if m_spec.get("ids", True):
                boxes = boxes_from_labels(labels, id_cfg.get("min_component_share", 0.1),
                                          id_cfg.get("min_id_area_share", 0.0005))
                ident = track_stats(boxes, fps, id_cfg.get("min_track_seconds", 1.0), id_cfg.get("jump_factor", 1.0))
                if gt is not None:
                    ident["ground_truth"] = identity_vs_ground_truth(boxes, gt, id_cfg.get("iou_threshold", 0.5))
            kv = None
            if keep_ids:
                kv = score_keep_visible(
                    labels, poses, gt, keep_ids,
                    min_keypoint_confidence=leak_cfg.get("min_keypoint_confidence", 0.5),
                    min_visible_keypoints=leak_cfg.get("min_visible_keypoints", 3),
                    cover_threshold=leak_cfg.get("cover_threshold", 0.5),
                    dilate_px=leak_cfg.get("dilate_px", 2),
                )
            per_method[method] = {"masks": m_spec["masks"], "leak": leaks, "identity": ident, "keep_visible": kv}
            print(f"[leak-identity] {video_name} / {method}: {leaks['leak_frames']} leak frames, "
                  f"{leaks['face_leak_frames']} face-leak frames, {ident['ids'] if ident else 'no'} IDs")
        results["videos"][video_name] = {"video": path, "fps": fps, "case": video.get("case"),
                                         "case_description": case["description"] if case else None,
                                         "lead_scores": case["lead_scores"] if case else None,
                                         "ground_truth": video.get("ground_truth"), "methods": per_method}

    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    with open(os.path.join(out_dir, "report.md"), "w") as fh:
        fh.write(markdown_report(results))
    print(f"[leak-identity] written to {out_dir}")
    return results


def _entry_name(video: Dict, taken: Dict) -> str:
    """Name of a video entry in the results: its `name`, else the file name; the case is added when the
    same file is listed twice, then a number if needed."""
    if video.get("name"):
        if video["name"] in taken:
            raise ValueError(f"two videos are named '{video['name']}'")
        return video["name"]
    name = os.path.splitext(os.path.basename(video["video"]))[0]
    if name in taken and video.get("case"):
        name = f"{name} ({video['case']})"
    base, n = name, 2
    while name in taken:
        name, n = f"{base} {n}", n + 1
    return name


def run_pose_probe(video_path: str, probe: Dict, batch: int = 16):
    """Pose model on the original video. Returns one (persons, 17, 3) array per frame, and the fps."""
    from ultralytics import YOLO  # imported here so the scoring functions work without ultralytics

    model = YOLO(_weights_path(probe.get("weights", "yolo11x-pose.pt")))
    conf = probe.get("detection_confidence", 0.25)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    poses: List[np.ndarray] = []
    chunk = []
    while True:
        ok, frame = cap.read()
        if ok:
            chunk.append(frame)
        if chunk and (len(chunk) == batch or not ok):
            for r in model.predict(chunk, conf=conf, verbose=False):
                poses.append(np.zeros((0, 17, 3)) if r.keypoints is None else r.keypoints.data.cpu().numpy())
            chunk = []
        if not ok:
            break
    cap.release()
    return poses, float(fps)


def _weights_path(weights: str) -> str:
    if os.path.isabs(weights):
        return weights
    for folder in ("/weights/user_weights", "/weights/pre_built"):
        candidate = os.path.join(folder, weights)
        if os.path.exists(candidate):
            return candidate
    return weights  # ultralytics downloads its own published weights by name


def markdown_report(results: Dict) -> str:
    lines = [f"# Leak + identity: {results['name']}", ""]
    for video_name, v in results["videos"].items():
        has_gt = v["ground_truth"] is not None
        lines += [f"## {video_name}", ""]
        if v.get("case"):
            lines += [f"Case: **{v['case']}**. {v['case_description']}",
                      f"Scores that matter most here: {', '.join(v['lead_scores'])}.", ""]
        head = "| Method | Leak frames | Face-leak frames | Leaked people | Face-leaked people | Mean keypoint cover | IDs | Short IDs | Suspected transfers |"
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        if has_gt:
            head += " IDF1 | ID switches | ID transfers |"
            sep += "---:|---:|---:|"
        lines += [head, sep]
        for method, m in v["methods"].items():
            lk, idn = m["leak"], m["identity"]
            row = (f"| {method} | {lk['leak_frames']} | {lk['face_leak_frames']} | "
                   f"{_count_share(lk['leaked_people'], lk['leaked_people_share'])} | "
                   f"{_count_share(lk['face_leaked_people'], lk['face_leaked_people_share'])} | {lk['mean_keypoint_cover']} | ")
            if idn is None:
                row += "– | – | – |" + (" – | – | – |" if has_gt else "")
            else:
                row += f"{idn['ids']} | {idn['short_ids']} | {idn['suspected_transfers']} |"
                if has_gt:
                    g = idn["ground_truth"]
                    row += f" {g['idf1']} | {g['id_switches']} | {g['id_transfers']} |"
            lines.append(row)
        first = next(iter(v["methods"].values()))["leak"]
        lines += ["", f"{first['frames']} frames, {first['frames_with_person']} with at least one person found by the pose probe, "
                  f"{first['person_frames']} person-frames (one person in one frame). "
                  "Leaked people count person-frames; the share is of all person-frames.", ""]
        kv_rows = [(method, m["keep_visible"]) for method, m in v["methods"].items() if m.get("keep_visible")]
        if kv_rows:
            lines += [f"Keep visible: ground-truth IDs {kv_rows[0][1]['keep_visible_ids']}.", "",
                      "| Method | Protected leak frames | Protected face-leak frames | Kept person hidden (frames) |",
                      "|---|---:|---:|---:|"]
            for method, kv in kv_rows:
                lines.append(f"| {method} | {kv['protected_leak_frames']} | {kv['protected_face_leak_frames']} | "
                             f"{kv['kept_hidden_frames']} |")
            lines.append("")
    return "\n".join(lines)


def _count_share(n, share) -> str:
    return f"{n} ({share:.0%})" if share is not None else str(n)
