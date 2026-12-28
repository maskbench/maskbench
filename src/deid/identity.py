"""Identity scores: are the IDs stable, and does an ID ever move to another person?

Without ground truth we can only count IDs and flag suspicious moments:
- ids, ids_at_least_min, short_ids: how many IDs, and how many last less than `min_track_seconds`.
- suspected_transfers: an ID whose box jumps further than `jump_factor` box diagonals between two
  appearances. These are candidates to check by eye, not confirmed errors.

With ground truth (MOT text format: frame,id,x,y,w,h,... with frames counted from 1) we also report:
- idf1, idp, idr: identity F1, precision and recall (Ristani et al. 2016).
- id_switches: a true person is picked up by a different ID than before (CLEAR MOT definition).
- id_transfers: an ID is picked up by a different true person than before. This is the failure that
  matters most when IDs decide who stays visible, because the wrong person is then shown.
- merged_ids: IDs that cover more than one true person over the video.
- fragmented_people: true people covered by more than one ID over the video.
"""
from collections import defaultdict
from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from deid.masks import Box

Boxes = Dict[int, Dict[int, Box]]  # {frame index: {id: box}}


def track_stats(boxes: Boxes, fps: float, min_track_seconds: float = 1.0, jump_factor: float = 1.0) -> Dict:
    frames_per_id = defaultdict(int)
    last_seen: Dict[int, Box] = {}
    suspected = []
    ids_per_frame = []
    for f in sorted(boxes):
        ids_per_frame.append(len(boxes[f]))
        for i, b in boxes[f].items():
            frames_per_id[i] += 1
            if i in last_seen and _jump(last_seen[i], b) > jump_factor:
                suspected.append({"frame": f, "id": i, "jump_in_box_diagonals": round(_jump(last_seen[i], b), 2)})
            last_seen[i] = b
    min_frames = min_track_seconds * fps
    lengths = sorted(frames_per_id.values(), reverse=True)
    return {
        "ids": len(lengths),
        "ids_at_least_min": sum(n >= min_frames for n in lengths),
        "short_ids": sum(n < min_frames for n in lengths),
        "mean_ids_per_frame": round(float(np.mean(ids_per_frame)), 2) if ids_per_frame else 0.0,
        "id_lengths_frames": lengths,
        "suspected_transfers": len(suspected),
        "suspected_transfer_events": suspected,
    }


def load_mot(path: str) -> Boxes:
    """MOT text file (frame,id,x,y,w,h,...; frames from 1) to {frame index from 0: {id: box}}."""
    boxes: Boxes = defaultdict(dict)
    with open(path) as fh:
        for line in fh:
            p = line.strip().split(",")
            if len(p) < 6:
                continue
            f, i = int(float(p[0])) - 1, int(float(p[1]))
            x, y, w, h = map(float, p[2:6])
            boxes[f][i] = (x, y, x + w, y + h)
    return dict(boxes)


def identity_vs_ground_truth(pred: Boxes, gt: Boxes, iou_threshold: float = 0.5) -> Dict:
    frames = sorted(set(pred) | set(gt))
    gt_ids = sorted({i for f in gt.values() for i in f})
    pred_ids = sorted({i for f in pred.values() for i in f})
    gi = {g: k for k, g in enumerate(gt_ids)}
    pi = {p: k for k, p in enumerate(pred_ids)}
    overlap = np.zeros((len(gt_ids), len(pred_ids)))  # frames where gt g and pred p overlap enough
    n_gt = n_pred = 0
    last_pred_for_gt: Dict[int, int] = {}
    last_gt_for_pred: Dict[int, int] = {}
    switches = transfers = 0
    switch_events, transfer_events = [], []
    gt_to_preds = defaultdict(set)
    pred_to_gts = defaultdict(set)

    for f in frames:
        g_boxes = gt.get(f, {})
        p_boxes = pred.get(f, {})
        n_gt += len(g_boxes)
        n_pred += len(p_boxes)
        if not g_boxes or not p_boxes:
            continue
        gl, pl = list(g_boxes), list(p_boxes)
        ious = np.array([[iou(g_boxes[g], p_boxes[p]) for p in pl] for g in gl])
        for a, g in enumerate(gl):
            for b, p in enumerate(pl):
                if ious[a, b] >= iou_threshold:
                    overlap[gi[g], pi[p]] += 1
        rows, cols = linear_sum_assignment(-ious)
        for a, b in zip(rows, cols):
            if ious[a, b] < iou_threshold:
                continue
            g, p = gl[a], pl[b]
            gt_to_preds[g].add(p)
            pred_to_gts[p].add(g)
            if g in last_pred_for_gt and last_pred_for_gt[g] != p:
                switches += 1
                switch_events.append({"frame": f, "person": g, "from_id": last_pred_for_gt[g], "to_id": p})
            if p in last_gt_for_pred and last_gt_for_pred[p] != g:
                transfers += 1
                transfer_events.append({"frame": f, "id": p, "from_person": last_gt_for_pred[p], "to_person": g})
            last_pred_for_gt[g] = p
            last_gt_for_pred[p] = g

    idtp = 0.0
    if overlap.size:
        r, c = linear_sum_assignment(-overlap)
        idtp = float(overlap[r, c].sum())
    return {
        "gt_people": len(gt_ids),
        "idf1": _ratio(2 * idtp, n_gt + n_pred),
        "idp": _ratio(idtp, n_pred),
        "idr": _ratio(idtp, n_gt),
        "id_switches": switches,
        "id_transfers": transfers,
        "merged_ids": sum(len(s) > 1 for s in pred_to_gts.values()),
        "fragmented_people": sum(len(s) > 1 for s in gt_to_preds.values()),
        "id_switch_events": switch_events,
        "id_transfer_events": transfer_events,
    }


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _jump(a: Box, b: Box) -> float:
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    diag = np.hypot(a[2] - a[0], a[3] - a[1])
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]) / diag) if diag > 0 else 0.0


def _ratio(a: float, b: float) -> Optional[float]:
    return round(a / b, 4) if b else None
