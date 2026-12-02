"""
Synthetic round-trip tests: small hand-made pose JSON -> VideoPoseResult.from_json -> NpzFormat.save_npz,
then compare with the independent checker in npz_equivalence.py. No real data is needed.

Run from maskbench/src:  python -m unittest tests.save_formats.test_npz_equivalence -v
"""
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np


def _stub_if_missing(name, **attrs):
    """Allow importing NpzFormat in a lightweight env without the full Docker deps.
    tqdm/filelock are only used at runtime and `datasets.Dataset` (needs mediapipe) only as a type hint,
    none of which save_npz touches. In the full env the real modules import and nothing is stubbed."""
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod


_stub_if_missing("tqdm", tqdm=lambda *a, **k: None)
_stub_if_missing("filelock", FileLock=object)
_stub_if_missing("datasets", Dataset=object)

# "# noqa: E402" below tells linters (flake8/ruff) not to flag "import not at top of file":
# these imports must come after the stubs above, so they are intentionally late. No effect at runtime.

from pose_result_class import VideoPoseResult  # noqa: E402
from save_formats.npz_format import NpzFormat  # noqa: E402
from tests.save_formats.npz_equivalence import check_pair, expected_arrays  # noqa: E402

VIDEO = "Ecolang_ad00_0_Gesture_Move"
N_BODY, N_HAND = 33, 21
rng = np.random.default_rng(0)


def _kps(n, dims, hand=None, conf=True):
    out = []
    for _ in range(n):
        kp = {"x": float(rng.random()), "y": float(rng.random()), "z": float(rng.random()) if dims == 3 else None,
              "hand": hand, "confidence": float(rng.random()) if conf else None}
        out.append(kp)
    return out


def make_frame(i, body=True, left=True, right=True, n_persons=1, conf=True, right_label=1):
    hands, hands_w = [], []
    if left:
        hands.append({"keypoints": _kps(N_HAND, 2, 0, conf), "id": None})
        hands_w.append({"keypoints": _kps(N_HAND, 3, 0, conf), "id": None})
    if right:
        hands.append({"keypoints": _kps(N_HAND, 2, right_label, conf), "id": None})
        hands_w.append({"keypoints": _kps(N_HAND, 3, right_label, conf), "id": None})
    persons = [{"keypoints": _kps(N_BODY, 2, None, conf), "id": None} for _ in range(n_persons)] if body else []
    persons_w = [{"keypoints": _kps(N_BODY, 3, None, conf), "id": None} for _ in range(n_persons)] if body else []
    return {"frame_idx": i, "persons": persons, "persons_world_landmark": persons_w,
            "hands": hands, "hands_world_landmark": hands_w}


class _StubCheckpointer:
    """Mimics Checkpointer.exists/load_pose_result, loading through the real from_json."""

    def __init__(self, root):
        self.checkpoint_dir = str(root)
        self.root = Path(root)

    def json_path(self, est, video):
        return self.root / "poses" / est / f"{video}_poses.json"

    def exists(self, est, video):
        return self.json_path(est, video).exists()

    def load_pose_result(self, est, video):
        return VideoPoseResult.from_json(str(self.json_path(est, video)), video)


class TestNpzEquivalence(unittest.TestCase):
    EST = "MediaPipePoseWorldLandmarker"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ckpt = _StubCheckpointer(self.tmp)
        self.fmt = NpzFormat("npz", self.ckpt)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_json(self, frames, video=VIDEO):
        p = self.ckpt.json_path(self.EST, video)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"fps": 25, "frame_width": 1920, "frame_height": 1080,
                                 "frames": frames, "video_name": video}))
        return p

    def convert(self, frames, video=VIDEO):
        j = self.write_json(frames, video)
        self.fmt.save_npz(video, self.EST)
        return j, self.tmp / "npz" / self.EST / f"{video}.npz"

    def assertNoFail(self, issues):
        fails = [i for i in issues if i[0] == "FAIL"]
        self.assertEqual(fails, [], fails)

    # ---- round trips that must match exactly
    def test_all_present(self):
        j, n = self.convert([make_frame(i) for i in range(5)])
        issues, stats = check_pair(j, n)
        self.assertNoFail(issues)
        self.assertEqual(stats["npz_present_image_left_hand_landmarks"], 5)
        self.assertEqual(stats["npz_present_world_right_hand_landmarks"], 5)

    def test_hands_mixed_across_frames(self):
        frames = [make_frame(0, left=True, right=False), make_frame(1, left=False, right=True),
                  make_frame(2, left=False, right=False), make_frame(3, body=False), make_frame(4)]
        j, n = self.convert(frames)
        issues, stats = check_pair(j, n)
        self.assertNoFail(issues)
        self.assertEqual(stats["npz_present_image_left_hand_landmarks"], 3)
        self.assertEqual(stats["npz_present_image_right_hand_landmarks"], 3)
        self.assertEqual(stats["npz_present_image_body_landmarks"], 4)
        with np.load(n) as z:
            self.assertTrue(np.isnan(z["image_left_hand_landmarks"][1]).all())
            self.assertFalse(np.isnan(z["image_left_hand_landmarks"][0]).any())

    def test_no_hands_anywhere(self):
        j, n = self.convert([make_frame(i, left=False, right=False) for i in range(3)])
        issues, _ = check_pair(j, n)
        self.assertNoFail(issues)
        with np.load(n) as z:
            self.assertEqual(z["world_left_hand_landmarks"].shape, (3, N_HAND, 4))
            self.assertEqual(z["image_right_hand_landmarks"].shape, (3, N_HAND, 3))

    def test_missing_confidence_becomes_nan(self):
        j, n = self.convert([make_frame(i, conf=False) for i in range(2)])
        self.assertNoFail(check_pair(j, n)[0])

    def test_two_persons_keeps_first_and_warns(self):
        j, n = self.convert([make_frame(i, n_persons=2) for i in range(2)])
        issues, _ = check_pair(j, n)
        self.assertNoFail(issues)
        self.assertTrue(any(c == "dropped_by_converter" and ">1 person" in d for _, c, d in issues))

    def test_all_none_person_is_fine(self):
        """Estimator sets out-of-frame / low-confidence keypoints to None; None -> NaN is expected, not a FAIL."""
        frames = [make_frame(i) for i in range(3)]
        for kp in frames[1]["persons"][0]["keypoints"] + frames[1]["persons_world_landmark"][0]["keypoints"]:
            kp.update(x=None, y=None, z=None, confidence=None)
        j, n = self.convert(frames)
        issues, stats = check_pair(j, n)
        self.assertNoFail(issues)
        self.assertEqual(stats["json_present_image_body_landmarks"], 2)
        self.assertEqual(stats["npz_present_image_body_landmarks"], 2)

    def test_empty_first_person_with_data_in_second_warns(self):
        frames = [make_frame(i, n_persons=2) for i in range(2)]
        for kp in frames[0]["persons"][0]["keypoints"]:
            kp.update(x=None, y=None, confidence=None)
        j, n = self.convert(frames)
        issues, _ = check_pair(j, n)
        self.assertNoFail(issues)  # matches converter's "first person only" rule; reported as WARN
        self.assertTrue(any(s == "WARN" and "person [0] has no data" in d for s, _, d in issues), issues)

    # ---- the checker must catch real breakage
    def test_detects_lost_numbers(self):
        j, n = self.convert([make_frame(i) for i in range(3)])
        with np.load(n) as z:
            d = dict(z)
        d["image_right_hand_landmarks"][2, 4, 0] = np.nan  # one number lost, frame still has data
        np.savez(n, **d)
        issues, _ = check_pair(j, n)
        self.assertTrue(any(s == "FAIL" and c == "lost_values" for s, c, _ in issues), issues)

    def test_detects_dropped_hands_in_npz(self):
        j, n = self.convert([make_frame(i) for i in range(3)])
        with np.load(n) as z:
            d = dict(z)
        d["image_left_hand_landmarks"][:] = np.nan
        np.savez(n, **d)
        issues, _ = check_pair(j, n)
        self.assertTrue(any(s == "FAIL" and c == "presence" for s, c, _ in issues), issues)

    def test_detects_from_json_hand_bug(self):
        """Simulate the earlier bug: a loader that loses hands. The checker reads raw JSON, so it must FAIL."""
        original = self.ckpt.load_pose_result

        def buggy(est, video):
            r = original(est, video)
            for f in r.frames:
                f.hands, f.hands_world_landmark = [], []
            return r

        self.ckpt.load_pose_result = buggy
        j, n = self.convert([make_frame(i) for i in range(3)])
        issues, _ = check_pair(j, n)
        failing = {(c, d.split(":")[0]) for s, c, d in issues if s == "FAIL" and c == "presence"}
        self.assertEqual(len(failing), 4, issues)  # all four hand arrays

    def test_detects_pickled_object_and_keeps_checking(self):
        """An object array (e.g. None label from an old npz) is reported as FAIL; other keys are still checked."""
        j, n = self.convert([make_frame(i) for i in range(3)])
        with np.load(n) as z:
            d = dict(z)
        d["clip_id"] = None
        d["image_left_hand_landmarks"][:] = np.nan
        np.savez(n, **d)
        issues, stats = check_pair(j, n)
        self.assertIn(("FAIL", "pickled"), {(s, c) for s, c, _ in issues if "clip_id" in _}, issues)
        self.assertTrue(any(s == "FAIL" and c == "presence" for s, c, _ in issues), issues)
        self.assertEqual(stats["npz_present_image_left_hand_landmarks"], 0)

    def test_detects_value_corruption(self):
        j, n = self.convert([make_frame(i) for i in range(3)])
        with np.load(n) as z:
            d = dict(z)
        d["world_body_landmarks"][1, 5, 0] += 0.01
        np.savez(n, **d)
        issues, _ = check_pair(j, n)
        self.assertTrue(any(s == "FAIL" and c == "values" for s, c, _ in issues), issues)

    def test_flags_stale_npz(self):
        """save_npz never overwrites an existing npz, so an old (buggy) file survives a rerun."""
        j, n = self.convert([make_frame(i) for i in range(2)])
        old = n.stat().st_mtime - 3600
        os.utime(n, (old, old))
        self.fmt.save_npz(VIDEO, self.EST)  # rerun: skipped
        self.assertEqual(n.stat().st_mtime, old)
        issues, _ = check_pair(j, n)
        self.assertTrue(any(s == "WARN" and c == "stale" for s, c, _ in issues), issues)

    # ---- documents current converter limitations
    def test_same_side_hands_cannot_be_saved(self):
        """Two hands labelled left in one frame -> 42 rows -> ragged array; save_npz raises
        (in save_pose_results this is only logged, so the npz is silently missing)."""
        frames = [make_frame(0), make_frame(1, right_label=0)]
        j = self.write_json(frames)
        with self.assertRaises(ValueError):
            self.fmt.save_npz(VIDEO, self.EST)
        _, _, notes = expected_arrays(json.loads(j.read_text()))
        self.assertTrue(any("instead of 21" in k for k in notes), notes)

    def test_unparseable_name_metadata(self):
        j, n = self.convert([make_frame(0)], video="Ecolang_ad00")
        issues, _ = check_pair(j, n)
        self.assertNoFail(issues)
        # unparsed labels are stored as NaN, so a plain np.load (no allow_pickle) can read every key
        self.assertFalse(any(c == "pickled" for _, c, _ in issues), issues)
        with np.load(n) as z:
            for key in z.files:
                z[key]
            self.assertTrue(np.isnan(z["clip_id"]))
            self.assertEqual(str(z["speaker"]), "ad00")


if __name__ == "__main__":
    unittest.main()
