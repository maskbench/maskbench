import numpy as np

from deid.keep_visible import score_keep_visible

TEACHER_BOX = (0.0, 0.0, 20.0, 40.0)   # left half
CHILD_BOX = (40.0, 0.0, 60.0, 40.0)    # right half


def person(x0):
    """A person with 7 confident keypoints (5 face + 2 body) around x0..x0+10."""
    kp = np.zeros((17, 3))
    for k in range(7):
        kp[k] = (x0 + k, 10 + 2 * k, 0.9)
    return kp


def run(mask_teacher, mask_child, gt=None, keep=(1,)):
    labels = np.zeros((1, 40, 80), np.uint8)
    if mask_teacher:
        labels[0, :, 0:20] = 1
    if mask_child:
        labels[0, :, 40:60] = 2
    poses = [np.stack([person(5), person(45)])]
    gt = gt if gt is not None else {0: {1: TEACHER_BOX, 2: CHILD_BOX}}
    return score_keep_visible(labels, poses, gt, keep, dilate_px=0)


def test_teacher_visible_child_masked_is_correct():
    r = run(mask_teacher=False, mask_child=True)
    assert r["protected_leak_frames"] == 0
    assert r["protected_face_leak_frames"] == 0
    assert r["kept_hidden_frames"] == 0
    assert r["kept_person_frames"] == 1 and r["protected_person_frames"] == 1


def test_child_shown_is_a_protected_leak():
    r = run(mask_teacher=False, mask_child=False)
    assert r["protected_leak_frames"] == 1
    assert r["protected_face_leak_frames"] == 1


def test_teacher_masked_is_lost_utility_not_a_leak():
    r = run(mask_teacher=True, mask_child=True)
    assert r["kept_hidden_frames"] == 1
    assert r["protected_leak_frames"] == 0


def test_unannotated_person_counts_as_protected():
    r = run(mask_teacher=False, mask_child=False, gt={0: {1: TEACHER_BOX}})
    assert r["protected_leak_frames"] == 1
