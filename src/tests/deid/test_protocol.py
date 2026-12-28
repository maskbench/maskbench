import json

import numpy as np
import pytest

from deid import protocol


def person(x0):
    kp = np.zeros((17, 3))
    for k in range(7):
        kp[k] = (x0 + k, 10 + 2 * k, 0.9)
    return kp


@pytest.fixture
def classroom(tmp_path, monkeypatch):
    """Teacher (GT 1) left, child (GT 2) right, 4 frames. Method 'good' masks only the child;
    method 'bad' gives the child the teacher's ID in the last frame and leaves the child unmasked there."""
    n = 4
    monkeypatch.setattr(protocol, "run_pose_probe", lambda path, probe: ([np.stack([person(5), person(45)])] * n, 25.0))
    good = np.zeros((n, 40, 80), np.uint8)
    good[:, :, 40:60] = 2
    bad = good.copy()
    bad[3] = 0
    bad[3, :, 0:20] = 1  # mask the teacher instead of the child
    np.savez(tmp_path / "good.npz", labels=good)
    np.savez(tmp_path / "bad.npz", labels=bad)
    gt = tmp_path / "gt.txt"
    gt.write_text("".join(f"{f},1,0,0,20,40\n{f},2,40,0,20,40\n" for f in range(1, n + 1)))
    spec = {"name": "t", "videos": [{"video": "class.mp4", "case": "classroom", "ground_truth": str(gt),
                                     "keep_visible": [1],
                                     "methods": {"good": str(tmp_path / "good.npz"), "bad": str(tmp_path / "bad.npz")}}]}
    return spec, tmp_path


def test_classroom_case_end_to_end(classroom):
    spec, out = classroom
    res = protocol.run_protocol(spec, output_root=str(out))
    m = res["videos"]["class"]["methods"]
    assert m["good"]["keep_visible"]["protected_leak_frames"] == 0
    assert m["good"]["keep_visible"]["kept_hidden_frames"] == 0
    assert m["bad"]["keep_visible"]["protected_leak_frames"] == 1
    assert m["bad"]["keep_visible"]["kept_hidden_frames"] == 1
    # the teacher gets a new ID and the child's ID ends: no ID changed person
    assert m["bad"]["identity"]["ground_truth"]["id_switches"] == 0
    assert m["bad"]["identity"]["ground_truth"]["id_transfers"] == 0
    report = (out / "leak-identity" / "t" / "report.md").read_text()
    assert "Case: **classroom**" in report and "Protected leak frames" in report
    json.loads((out / "leak-identity" / "t" / "results.json").read_text())


def test_keep_visible_without_ground_truth_is_refused(classroom):
    spec, out = classroom
    del spec["videos"][0]["ground_truth"]
    with pytest.raises(ValueError):
        protocol.run_protocol(spec, output_root=str(out))


def test_unknown_case_is_refused(classroom):
    spec, out = classroom
    spec["videos"][0]["case"] = "kitchen"
    with pytest.raises(ValueError):
        protocol.run_protocol(spec, output_root=str(out))


def test_same_video_twice_is_kept_apart_and_probed_once(classroom, monkeypatch):
    spec, out = classroom
    calls = []
    probe = protocol.run_pose_probe
    monkeypatch.setattr(protocol, "run_pose_probe", lambda path, p: calls.append(path) or probe(path, p))
    second = dict(spec["videos"][0], case="crowd")
    del second["keep_visible"]
    spec["videos"].append(second)
    res = protocol.run_protocol(spec, output_root=str(out))
    assert list(res["videos"]) == ["class", "class (crowd)"]
    assert res["videos"]["class (crowd)"]["methods"]["good"]["keep_visible"] is None
    assert calls == ["class.mp4"]


def test_duplicate_names_are_refused(classroom):
    spec, out = classroom
    spec["videos"][0]["name"] = "a"
    spec["videos"].append(dict(spec["videos"][0]))
    with pytest.raises(ValueError):
        protocol.run_protocol(spec, output_root=str(out))
