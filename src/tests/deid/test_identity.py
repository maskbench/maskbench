import numpy as np
import pytest

from deid.identity import identity_vs_ground_truth, iou, load_mot, track_stats
from deid.masks import boxes_from_labels

A = (0.0, 0.0, 10.0, 20.0)   # person A stands on the left
B = (50.0, 0.0, 60.0, 20.0)  # person B stands on the right


def test_iou():
    assert iou(A, A) == 1.0
    assert iou(A, B) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_boxes_from_labels():
    labels = np.zeros((1, 30, 70), np.uint8)
    labels[0, 0:20, 0:10] = 1
    labels[0, 0:20, 50:60] = 7
    assert boxes_from_labels(labels) == {0: {1: A, 7: B}}


def test_stray_mask_pieces_do_not_stretch_the_box():
    labels = np.zeros((1, 30, 70), np.uint8)
    labels[0, 0:20, 0:10] = 1
    labels[0, 29, 69] = 1  # one stray pixel far away
    assert boxes_from_labels(labels) == {0: {1: A}}


def test_leftover_specks_are_not_an_id():
    labels = np.zeros((1, 30, 70), np.uint8)
    labels[0, 0:20, 0:10] = 1
    labels[0, 5, 40] = 9  # one pixel left over from a person who has gone
    assert boxes_from_labels(labels) == {0: {1: A}}


def test_track_stats_counts_short_ids_and_flags_jumps():
    boxes = {f: {1: A} for f in range(30)}
    boxes[30] = {1: B}            # ID 1 jumps to the other side: a suspected transfer
    boxes[31] = {1: B, 2: A}      # ID 2 lasts one frame
    s = track_stats(boxes, fps=25, min_track_seconds=1.0)
    assert s["ids"] == 2
    assert s["short_ids"] == 1
    assert s["suspected_transfers"] == 1
    assert s["suspected_transfer_events"][0]["frame"] == 30


def test_perfect_tracking():
    gt = {f: {1: A, 2: B} for f in range(10)}
    pred = {f: {5: A, 6: B} for f in range(10)}
    r = identity_vs_ground_truth(pred, gt)
    assert r["idf1"] == 1.0
    assert r["id_switches"] == 0 and r["id_transfers"] == 0
    assert r["merged_ids"] == 0 and r["fragmented_people"] == 0


def test_split_person_is_a_switch_not_a_transfer():
    gt = {f: {1: A} for f in range(10)}
    pred = {f: {5 if f < 5 else 6: A} for f in range(10)}
    r = identity_vs_ground_truth(pred, gt)
    assert r["id_switches"] == 1
    assert r["id_transfers"] == 0
    assert r["fragmented_people"] == 1
    assert r["idf1"] == 0.5


def test_id_handed_to_another_person_is_a_transfer():
    # A leaves at frame 5; B arrives and gets A's ID 5 (the BoT-SORT failure on the hospital clip)
    gt = {f: ({1: A} if f < 5 else {2: B}) for f in range(10)}
    pred = {f: {5: (A if f < 5 else B)} for f in range(10)}
    r = identity_vs_ground_truth(pred, gt)
    assert r["id_transfers"] == 1
    assert r["id_transfer_events"][0] == {"frame": 5, "id": 5, "from_person": 1, "to_person": 2}
    assert r["id_switches"] == 0
    assert r["merged_ids"] == 1


def test_load_mot(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("1,3,0,0,10,20,1,-1,-1,-1\n2,3,50,0,10,20,1,-1,-1,-1\n")
    assert load_mot(str(p)) == {0: {3: A}, 1: {3: B}}
