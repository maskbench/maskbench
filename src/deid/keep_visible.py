"""Keep-visible scoring: some people are meant to stay unmasked (for example the teacher in a classroom).

Needs ground truth boxes (MOT format) and the ground-truth IDs of the people who should stay visible.
Every person the pose probe finds is assigned to a ground-truth person: the box that holds most of
their visible keypoints (at least `min_inside_share`). Then:

- protected_leak_frames: frames where someone who should be masked shows through
  (fewer than `cover_threshold` of their keypoints masked). People the ground truth does not know
  about count as protected, so a missing annotation can only make the score stricter.
- protected_face_leak_frames: frames where a protected person's face keypoint is not masked.
- kept_hidden_frames: frames where a person who should stay visible is mostly masked (lost utility).
"""
from typing import Dict, Iterable, Sequence

import cv2
import numpy as np

from deid.identity import Boxes
from deid.leak import COCO_FACE_KEYPOINTS


def score_keep_visible(
    labels: np.ndarray,
    poses: Sequence[np.ndarray],
    gt: Boxes,
    keep_ids: Iterable[int],
    min_keypoint_confidence: float = 0.5,
    min_visible_keypoints: int = 3,
    cover_threshold: float = 0.5,
    dilate_px: int = 2,
    min_inside_share: float = 0.8,
    face_keypoints: Sequence[int] = COCO_FACE_KEYPOINTS,
) -> Dict:
    keep = set(keep_ids)
    n, h, w = labels.shape
    kernel = np.ones((3, 3), np.uint8)
    leak_frames, face_frames, hidden_frames = [], [], []
    protected_person_frames = kept_person_frames = 0
    for i in range(n):
        mask = labels[i] > 0
        if dilate_px > 0:
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=dilate_px) > 0
        leak = face = hidden = False
        for kp in poses[i]:
            vis = kp[kp[:, 2] > min_keypoint_confidence]
            if len(vis) < min_visible_keypoints:
                continue
            cover = _under(mask, vis, h, w).mean()
            if _assign(vis, gt.get(i, {}), min_inside_share) in keep:
                kept_person_frames += 1
                hidden |= cover >= cover_threshold
                continue
            protected_person_frames += 1
            leak |= cover < cover_threshold
            fk = kp[list(face_keypoints)]
            fk = fk[fk[:, 2] > min_keypoint_confidence]
            face |= bool(len(fk)) and not _under(mask, fk, h, w).all()
        if leak:
            leak_frames.append(i)
        if face:
            face_frames.append(i)
        if hidden:
            hidden_frames.append(i)
    return {
        "keep_visible_ids": sorted(keep),
        "protected_person_frames": protected_person_frames,
        "kept_person_frames": kept_person_frames,
        "protected_leak_frames": len(leak_frames),
        "protected_face_leak_frames": len(face_frames),
        "kept_hidden_frames": len(hidden_frames),
        "protected_leak_frame_indices": leak_frames,
        "protected_face_leak_frame_indices": face_frames,
        "kept_hidden_frame_indices": hidden_frames,
    }


def _assign(vis: np.ndarray, frame_gt: Dict, min_inside_share: float):
    best, best_share = None, 0.0
    for gid, (x1, y1, x2, y2) in frame_gt.items():
        share = float(((vis[:, 0] >= x1) & (vis[:, 0] <= x2) & (vis[:, 1] >= y1) & (vis[:, 1] <= y2)).mean())
        if share > best_share:
            best, best_share = gid, share
    return best if best_share >= min_inside_share else None


def _under(mask, kps, h, w):
    return mask[np.clip(kps[:, 1].astype(int), 0, h - 1), np.clip(kps[:, 0].astype(int), 0, w - 1)]
