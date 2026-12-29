"""Leak scores: does a person or a face show through the mask?

A pose model runs on the original (unmasked) video and finds every person. For each person we look
at the keypoints the pose model is sure about and check whether they lie under the mask.

- A person leaks in a frame when fewer than `cover_threshold` of their visible keypoints are masked.
- A face leaks when any visible face keypoint (COCO 0-4: nose, eyes, ears) is not masked.
- Leak frames count a frame once, however many people show; in crowds almost every frame then leaks.
  `leaked_people` and `face_leaked_people` count person-frames instead (one person in one frame), so
  methods stay comparable when many people are in view.
- Masks are dilated by `dilate_px` pixels first, so a keypoint on the mask edge does not count as a leak.

The pose model can miss people too, so these numbers are a lower bound on what shows through.
"""
from typing import Dict, List, Sequence

import cv2
import numpy as np

COCO_FACE_KEYPOINTS = (0, 1, 2, 3, 4)


def score_leaks(
    labels: np.ndarray,
    poses: Sequence[np.ndarray],
    min_keypoint_confidence: float = 0.5,
    min_visible_keypoints: int = 3,
    cover_threshold: float = 0.5,
    dilate_px: int = 2,
    face_keypoints: Sequence[int] = COCO_FACE_KEYPOINTS,
) -> Dict:
    """
    Args:
        labels: ID masks, shape (frames, height, width); anything > 0 counts as masked.
        poses: one array per frame of shape (persons, keypoints, 3) with x, y, confidence.
    Returns:
        Counts plus the frame indices of every leak and face leak.
    """
    n, h, w = labels.shape
    if len(poses) != n:
        raise ValueError(f"pose frames ({len(poses)}) and mask frames ({n}) differ")
    kernel = np.ones((3, 3), np.uint8)
    leak_frames: List[int] = []
    face_leak_frames: List[int] = []
    covers: List[float] = []
    person_frames = 0
    leaked_people = 0
    face_leaked_people = 0
    frames_with_person = 0
    for i in range(n):
        mask = labels[i] > 0
        if dilate_px > 0:
            mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=dilate_px) > 0
        leak = face = False
        counted = False
        for kp in poses[i]:
            vis = kp[kp[:, 2] > min_keypoint_confidence]
            if len(vis) < min_visible_keypoints:
                continue
            counted = True
            person_frames += 1
            cover = _under_mask(mask, vis, h, w).mean()
            covers.append(float(cover))
            if cover < cover_threshold:
                leak = True
                leaked_people += 1
            fk = kp[list(face_keypoints)]
            fk = fk[fk[:, 2] > min_keypoint_confidence]
            if len(fk) and not _under_mask(mask, fk, h, w).all():
                face = True
                face_leaked_people += 1
        frames_with_person += counted
        if leak:
            leak_frames.append(i)
        if face:
            face_leak_frames.append(i)
    return {
        "frames": n,
        "frames_with_person": frames_with_person,
        "person_frames": person_frames,
        "leak_frames": len(leak_frames),
        "face_leak_frames": len(face_leak_frames),
        "leak_frame_share": _share(len(leak_frames), frames_with_person),
        "face_leak_frame_share": _share(len(face_leak_frames), frames_with_person),
        "leaked_people": leaked_people,
        "face_leaked_people": face_leaked_people,
        "leaked_people_share": _share(leaked_people, person_frames),
        "face_leaked_people_share": _share(face_leaked_people, person_frames),
        "mean_keypoint_cover": round(float(np.mean(covers)), 3) if covers else None,
        "leak_frame_indices": leak_frames,
        "face_leak_frame_indices": face_leak_frames,
    }


def _under_mask(mask: np.ndarray, kps: np.ndarray, h: int, w: int) -> np.ndarray:
    ys = np.clip(kps[:, 1].astype(int), 0, h - 1)
    xs = np.clip(kps[:, 0].astype(int), 0, w - 1)
    return mask[ys, xs]


def _share(a: int, b: int):
    return round(a / b, 4) if b else None
