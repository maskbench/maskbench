import numpy as np
import pytest

from deid.leak import score_leaks


def person(points, conf=0.9):
    """17 COCO keypoints; the given (x, y) points fill the first slots, the rest are invisible."""
    kp = np.zeros((17, 3))
    for k, (x, y) in enumerate(points):
        kp[k] = (x, y, conf)
    return kp


def frame_poses(*people):
    return np.stack(people) if people else np.zeros((0, 17, 3))


# a person whose face keypoints (0-4) and body keypoints sit inside x 10..19, y 10..19
INSIDE = [(12, 12), (13, 12), (11, 12), (14, 12), (10, 12), (15, 15), (15, 18)]


def masks(n, filled):
    labels = np.zeros((n, 40, 40), np.uint8)
    for f in filled:
        labels[f, 10:20, 10:20] = 1
    return labels


def test_fully_masked_person_does_not_leak():
    res = score_leaks(masks(2, [0, 1]), [frame_poses(person(INSIDE))] * 2, dilate_px=0)
    assert res["leak_frames"] == 0
    assert res["face_leak_frames"] == 0
    assert res["mean_keypoint_cover"] == 1.0
    assert res["frames_with_person"] == 2


def test_unmasked_frame_counts_as_leak_and_face_leak():
    res = score_leaks(masks(3, [0, 2]), [frame_poses(person(INSIDE))] * 3, dilate_px=0)
    assert res["leak_frame_indices"] == [1]
    assert res["face_leak_frame_indices"] == [1]
    assert res["leak_frame_share"] == pytest.approx(1 / 3, abs=1e-4)


def test_face_outside_mask_is_a_face_leak_but_not_a_person_leak():
    # face keypoints at y=5 (above the mask), four body keypoints inside: 4 of 7 covered
    pts = [(12, 5), (13, 5), (11, 5)] + [(15, 12), (15, 14), (15, 16), (15, 18)]
    res = score_leaks(masks(1, [0]), [frame_poses(person(pts))], dilate_px=0)
    assert res["leak_frames"] == 0
    assert res["face_leak_frames"] == 1


def test_low_confidence_people_are_ignored():
    res = score_leaks(masks(1, []), [frame_poses(person(INSIDE, conf=0.3))])
    assert res["frames_with_person"] == 0
    assert res["leak_frames"] == 0


def test_dilation_forgives_keypoints_on_the_mask_edge():
    pts = [(21, 12), (21, 13), (21, 14), (21, 15)]  # one pixel right of the mask (x 10..19)
    assert score_leaks(masks(1, [0]), [frame_poses(person(pts))], dilate_px=0)["leak_frames"] == 1
    assert score_leaks(masks(1, [0]), [frame_poses(person(pts))], dilate_px=2)["leak_frames"] == 0


def test_frame_count_mismatch_raises():
    with pytest.raises(ValueError):
        score_leaks(masks(2, []), [frame_poses()])


def test_leaked_people_count_each_person_not_each_frame():
    # frame 0: masked person + unmasked person; frame 1: both unmasked
    outside = [(x + 20, y + 20) for x, y in INSIDE]
    poses = [frame_poses(person(INSIDE), person(outside))] * 2
    res = score_leaks(masks(2, [0]), poses, dilate_px=0)
    assert res["leak_frames"] == 2
    assert res["person_frames"] == 4
    assert res["leaked_people"] == 3
    assert res["face_leaked_people"] == 3
    assert res["leaked_people_share"] == pytest.approx(0.75)
