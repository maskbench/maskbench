"""Loading masking output.

A method's output is an ID mask per frame: an .npz file with an integer array "labels" of shape
(frames, height, width). 0 means not masked; any other value is the ID of the person under that pixel.
Methods that do not track people can write 1 for every masked pixel: the leak scores still apply,
the identity scores then only say that there is one ID.
"""
from typing import Dict, Tuple

import cv2
import numpy as np

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2


def load_labels(path: str) -> np.ndarray:
    labels = np.load(path)["labels"]
    if labels.ndim != 3:
        raise ValueError(f"{path}: 'labels' must have shape (frames, height, width), got {labels.shape}")
    return labels


def boxes_from_labels(
    labels: np.ndarray, min_component_share: float = 0.1, min_id_area_share: float = 0.0005
) -> Dict[int, Dict[int, Box]]:
    """Bounding box of every ID in every frame: {frame index: {id: (x1, y1, x2, y2)}}.

    Masks from video segmenters often break into pieces, and a few stray pixels far from the person
    would stretch the box. The box therefore only covers connected pieces that hold at least
    `min_component_share` of the ID's pixels in that frame.
    Segmenters can also keep a few leftover pixels of an ID after the person has gone. An ID covering
    less than `min_id_area_share` of the frame is left out of the boxes (it still counts as masked
    for the leak scores).
    """
    boxes = {}
    min_area = min_id_area_share * labels.shape[1] * labels.shape[2]
    for f in range(labels.shape[0]):
        frame = labels[f]
        ids, counts = np.unique(frame, return_counts=True)
        frame_boxes = {}
        for i in ids[(ids > 0) & (counts >= min_area)]:
            _, _, stats, _ = cv2.connectedComponentsWithStats((frame == i).astype(np.uint8), connectivity=8)
            stats = stats[1:]
            areas = stats[:, cv2.CC_STAT_AREA]
            kept = stats[areas >= min(min_component_share * areas.sum(), areas.max())]  # the largest piece always counts
            x1 = kept[:, cv2.CC_STAT_LEFT].min()
            y1 = kept[:, cv2.CC_STAT_TOP].min()
            x2 = (kept[:, cv2.CC_STAT_LEFT] + kept[:, cv2.CC_STAT_WIDTH]).max()
            y2 = (kept[:, cv2.CC_STAT_TOP] + kept[:, cv2.CC_STAT_HEIGHT]).max()
            frame_boxes[int(i)] = (float(x1), float(y1), float(x2), float(y2))
        boxes[f] = frame_boxes
    return boxes
