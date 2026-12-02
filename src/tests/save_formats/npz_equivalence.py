"""
Independent JSON -> NPZ equivalence checker for NpzFormat output.

The "expected" arrays are rebuilt from the raw pose JSON with plain `json.load`.
This deliberately does NOT use VideoPoseResult.from_json or NpzFormat.extract_*,
so a bug in those (e.g. the earlier one that dropped hand keypoints) cannot hide
itself by also being in the reference.

CLI (run from maskbench/src):
    # whole run directory (expects <root>/poses/<Estimator>/*_poses.json and <root>/npz/<Estimator>/*.npz)
    python tests/save_formats/npz_equivalence.py --root <run_dir> [--estimator NAME ...]
        [--sample N --seed S] [--fixed-after 2026-11-30T12:00] [--workers 8] [--report report.csv]

    # a single pair
    python tests/save_formats/npz_equivalence.py --pair <file_poses.json> <file.npz>

Exit code is 1 if any FAIL was found.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEFAULT_BODY_KPS = 33  # mediapipe pose (same default as NpzFormat)
DEFAULT_HAND_KPS = 21  # mediapipe hand

META_KEYS = ["video_name", "corpus", "speaker", "clip_id", "category", "subtype",
             "fps", "frame_width", "frame_height"]

# npz key -> (json frame field, spatial dims, hand side or None for body)
ARRAY_SPECS = {
    "image_body_landmarks": ("persons", 2, None),
    "world_body_landmarks": ("persons_world_landmark", 3, None),
    "image_left_hand_landmarks": ("hands", 2, 0),
    "image_right_hand_landmarks": ("hands", 2, 1),
    "world_left_hand_landmarks": ("hands_world_landmark", 3, 0),
    "world_right_hand_landmarks": ("hands_world_landmark", 3, 1),
}
EXPECTED_KEYS = set(META_KEYS) | set(ARRAY_SPECS)

MAX_WORLD_ABS = 5.0  # metres; mediapipe world landmarks are hip/wrist-centred


def _num(v):
    return np.nan if v is None else float(v)


def _row(kp, dims):
    return [_num(kp.get(c)) for c in ("x", "y", "z")[:dims]] + [_num(kp.get("confidence"))]


def _entries(frame, field):
    return frame.get(field) or []


def expected_arrays(data):
    """Rebuild the six landmark arrays from raw JSON.

    Returns (arrays, presence, notes):
      arrays:   npz key -> np.ndarray (T, K, dims+1), NaN where nothing was detected
      presence: npz key -> number of frames where the JSON has at least one numeric coordinate
                for that body/hand. Entries whose keypoints are all None (out of frame or below the
                confidence threshold) do not count: None -> NaN is expected.
      notes:    Counter of conditions the converter drops or cannot handle
    """
    frames = data.get("frames", []) or []
    notes = Counter()
    arrays, presence = {}, {}

    for key, (field, dims, side) in ARRAY_SPECS.items():
        if side is None:
            k = next((len(e[0]["keypoints"]) for f in frames
                      for e in [_entries(f, field)] if e and e[0].get("keypoints")), DEFAULT_BODY_KPS)
        else:
            k = next((len(h["keypoints"]) for f in frames
                      for h in _entries(f, field) if h.get("keypoints")), DEFAULT_HAND_KPS)

        out = np.full((len(frames), k, dims + 1), np.nan)
        present = 0
        for t, frame in enumerate(frames):
            ents = _entries(frame, field)
            if side is None:
                if len(ents) > 1: # entries
                    notes[f"{field}: frames with >1 person (only [0] kept)"] += 1
                kps = ents[0].get("keypoints") if ents and ents[0] else None
                rows = [_row(kp, dims) for kp in kps] if kps else []
                if not _has_coords(rows, dims) and any(
                        _has_coords([_row(kp, dims) for kp in e.get("keypoints") or []], dims) for e in ents[1:]):
                    notes[f"{field}: frames where person [0] has no data but another person does (lost)"] += 1
            else:
                if side == 0:  # count once per field
                    none_kps = sum(1 for h in ents for kp in h.get("keypoints") or [] if kp.get("hand") is None)
                    if none_kps:
                        notes[f"{field}: keypoints with hand=None (dropped)"] += none_kps
                rows = [_row(kp, dims) for h in ents for kp in h.get("keypoints") or [] if kp.get("hand") == side]
            if not rows:
                continue
            present += _has_coords(rows, dims)
            if len(rows) != k:
                # e.g. two hands both labelled left -> 42 rows; NpzFormat cannot build a regular array
                notes[f"{key}: frames with {len(rows)} keypoints instead of {k}"] += 1
                continue
            out[t] = rows
        arrays[key] = out
        presence[key] = present
    return arrays, presence, notes


def _has_coords(rows, dims):
    """True if any keypoint row has a numeric x/y(/z) (confidence alone does not count)."""
    return any(not np.isnan(v) for r in rows for v in r[:dims])


def _present_frames(arr, dims):
    """Frames with at least one numeric coordinate (confidence column excluded)."""
    if arr.ndim != 3 or arr.shape[0] == 0:
        return 0
    return int((~np.all(np.isnan(arr[..., :dims]), axis=(1, 2))).sum())


def _scalar(npz, key):
    v = npz[key]
    return v.item() if v.shape == () else v


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    try:
        fa, fb = float(a), float(b)
        return (np.isnan(fa) and np.isnan(fb)) or fa == fb
    except (TypeError, ValueError):
        return str(a) == str(b)


def _parse_filename(name):
    try:
        from utils import parse_filename
    except Exception as e:  # utils imports cv2
        return "unavailable", str(e)
    return "ok", parse_filename(name)


def check_pair(json_path, npz_path, fixed_after=None):
    """Compare one JSON/NPZ pair. Returns (issues, stats); issues are (status, check, detail)."""
    json_path, npz_path = Path(json_path), Path(npz_path)
    issues, stats = [], {}

    def add(status, check, detail):
        issues.append((status, check, detail))

    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except Exception as e:
        add("FAIL", "load_json", repr(e))
        return issues, stats
    # No allow_pickle: the npz must hold plain arrays only. np.load is lazy, so a pickled (object) array
    # only raises when its key is read; catch that per key, report it, and keep checking the rest.
    npz, pickled = {}, []
    try:
        with np.load(npz_path) as z:
            all_keys = set(z.files)
            for key in z.files:
                try:
                    npz[key] = z[key]
                except ValueError as e:
                    if "pickle" not in str(e):
                        raise
                    pickled.append(key)
    except Exception as e:
        add("FAIL", "load_npz", repr(e))
        return issues, stats
    for key in sorted(pickled):
        add("FAIL", "pickled", f"{key} is a pickled object array (e.g. None); np.load without allow_pickle fails")
    npz_keys = set(npz)  # loadable keys; pickled ones are skipped by the checks below

    # --- staleness: NpzFormat skips existing files, so old buggy outputs survive reruns
    npz_mtime = npz_path.stat().st_mtime
    if npz_mtime < json_path.stat().st_mtime:
        add("WARN", "stale", "npz is older than its json")
    if fixed_after is not None and npz_mtime < fixed_after.timestamp():
        add("FAIL", "stale", f"npz written {datetime.fromtimestamp(npz_mtime):%Y-%m-%d %H:%M}, before fix date {fixed_after}")

    # --- keys
    missing = EXPECTED_KEYS - all_keys
    extra = all_keys - EXPECTED_KEYS
    if missing:
        add("FAIL", "keys", f"missing {sorted(missing)}")
    if extra:
        add("WARN", "keys", f"unexpected {sorted(extra)}")

    # --- metadata
    video_name = json_path.name[: -len("_poses.json")] if json_path.name.endswith("_poses.json") else json_path.stem
    if "video_name" in npz_keys and str(_scalar(npz, "video_name")) != video_name:
        add("FAIL", "metadata", f"video_name {_scalar(npz, 'video_name')!r} != {video_name!r}")
    if data.get("video_name") not in (None, video_name):
        add("WARN", "metadata", f"json video_name {data.get('video_name')!r} differs from filename {video_name!r}")
    for key in ("fps", "frame_width", "frame_height"):
        if key in npz_keys and not _same(_scalar(npz, key), data.get(key)):
            add("FAIL", "metadata", f"{key} npz={_scalar(npz, key)!r} json={data.get(key)!r}")
    status, parsed = _parse_filename(video_name)
    if status != "ok":
        add("WARN", "metadata", f"parse_filename unavailable, skipped label check: {parsed}")
    else:
        for key in ("corpus", "speaker", "clip_id", "category", "subtype"):
            exp = np.nan if parsed is None or parsed[key] is None else parsed[key]
            if key in npz_keys and not _same(_scalar(npz, key), exp):
                add("FAIL", "metadata", f"{key} npz={_scalar(npz, key)!r} expected={exp!r}")

    # --- arrays
    exp_arrays, presence, notes = expected_arrays(data)
    for note, n in notes.items():
        status = "FAIL" if "instead of" in note else "WARN"
        add(status, "dropped_by_converter", f"{note}: {n}")

    n_frames = len(data.get("frames", []) or [])
    stats["frames"] = n_frames
    for key, (field, dims, side) in ARRAY_SPECS.items():
        if key not in npz_keys:
            continue
        got = np.asarray(npz[key], dtype=float)
        exp = exp_arrays[key]
        stats[f"json_present_{key}"] = presence[key]
        npz_present = _present_frames(got, dims)
        stats[f"npz_present_{key}"] = npz_present

        if got.shape != exp.shape:
            add("FAIL", "shape", f"{key} npz {got.shape} != expected {exp.shape}")
        if presence[key] != npz_present:
            add("FAIL", "presence", f"{key}: json has numeric {field} data in {presence[key]} frames, npz in {npz_present}")
        if got.shape == exp.shape:
            # None in json -> NaN in npz is expected; only numbers must survive unchanged
            exp_nan, got_nan = np.isnan(exp), np.isnan(got)
            for check, mask, what in (
                ("lost_values", ~exp_nan & got_nan, "json has numbers, npz has NaN"),
                ("extra_values", exp_nan & ~got_nan, "json has None, npz has numbers"),
                ("values", ~exp_nan & ~got_nan & ~np.isclose(got, exp, rtol=1e-6, atol=1e-9), "numbers differ"),
            ):
                if mask.any():
                    frames_bad = np.unique(np.nonzero(mask)[0])
                    add("FAIL", check, f"{key}: {mask.sum()} values ({what}) in {len(frames_bad)} frames (first frame {frames_bad[0]})")

        # sanity
        if np.isinf(got).any():
            add("FAIL", "sanity", f"{key} contains inf")
        if got.ndim == 3 and got.size:
            conf = got[..., -1]
            if np.nanmin(conf, initial=0) < 0 or np.nanmax(conf, initial=0) > 1:
                add("WARN", "sanity", f"{key} confidence outside [0,1]")
            xyz = got[..., :dims]
            if key.startswith("world") and np.nanmax(np.abs(xyz), initial=0) > MAX_WORLD_ABS:
                add("WARN", "sanity", f"{key} has |coord| > {MAX_WORLD_ABS} m")
            if key.startswith("image") and not np.all(np.isnan(xyz)):
                stats[f"range_{key}"] = (float(np.nanmin(xyz)), float(np.nanmax(xyz)))

    for key in ARRAY_SPECS:
        if key in npz_keys and npz[key].shape[:1] != (n_frames,):
            add("FAIL", "frames", f"{key} has {npz[key].shape[:1]} frames, json has {n_frames}")
    return issues, stats


# ---------------------------------------------------------------- run-level helpers

def _category(video_name):
    status, parsed = _parse_filename(video_name)
    return (parsed or {}).get("category") if status == "ok" else None


def collect_pairs(root, estimators=None):
    """Returns (pairs, coverage_issues). pairs: list of (estimator, video, json_path, npz_path)."""
    root = Path(root)
    poses_dir, npz_dir = root / "poses", root / "npz"
    names = estimators or sorted({p.name for d in (poses_dir, npz_dir) if d.exists() for p in d.iterdir() if p.is_dir()})
    pairs, issues = [], []
    for est in names:
        jsons = {p.name[: -len("_poses.json")]: p for p in (poses_dir / est).glob("*_poses.json")}
        npzs = {p.stem: p for p in (npz_dir / est).glob("*.npz")}
        for video in sorted(set(jsons) | set(npzs)):
            j, n = jsons.get(video), npzs.get(video)
            where = f"{est}/{video}"
            if j is None:
                issues.append((where, "WARN", "coverage", "npz without json"))
                continue
            if n is None:
                issues.append((where, "FAIL", "coverage", "json without npz (save_npz error is only logged)"))
                continue
            if j.stat().st_size == 0:
                issues.append((where, "WARN", "coverage", "empty json"))
                continue
            if n.stat().st_size == 0:
                issues.append((where, "FAIL", "coverage", "empty npz"))
                continue
            pairs.append((est, video, j, n))
    return pairs, issues


def sample_pairs(pairs, n, seed):
    """Stratified sample: up to n per (estimator, category)."""
    groups = defaultdict(list)
    for p in pairs:
        groups[(p[0], _category(p[1]))].append(p)
    rng = random.Random(seed)
    out = []
    for key in sorted(groups, key=str):
        g = groups[key]
        out.extend(rng.sample(g, min(n, len(g))))
    return out


def issue_label(detail):
    """Detail text with per-file numbers replaced by N, so identical issue types group together.
    Numbers that are part of the message itself (e.g. "only [0] kept", ">1 person") are kept."""
    return re.sub(r"(?<![\[\w.>])\d+(?:\.\d+)?(?![\]\w])", "N", detail)


def _worker(args):
    est, video, j, n, fixed_after = args
    try:
        issues, stats = check_pair(j, n, fixed_after)
    except Exception as e:
        issues, stats = [("FAIL", "checker_error", repr(e))], {}
    return est, video, issues, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="run directory containing poses/ and npz/")
    ap.add_argument("--pair", nargs=2, metavar=("JSON", "NPZ"))
    ap.add_argument("--estimator", nargs="*")
    ap.add_argument("--sample", type=int, help="check only N random files per (estimator, category)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fixed-after", type=datetime.fromisoformat, help="FAIL npz files written before this time")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--report", default="npz_equivalence_report.csv")
    args = ap.parse_args(argv)

    if args.pair:
        issues, stats = check_pair(*args.pair, args.fixed_after)
        for status, check, detail in issues:
            print(f"{status:4} {check:22} {detail}")
        print("stats:", json.dumps(stats, indent=1))
        print("RESULT:", "FAIL" if any(i[0] == "FAIL" for i in issues) else "OK")
        return 1 if any(i[0] == "FAIL" for i in issues) else 0
    if not args.root:
        ap.error("give --root or --pair")

    pairs, coverage = collect_pairs(args.root, args.estimator)
    if args.sample:
        pairs = sample_pairs(pairs, args.sample, args.seed)
    print(f"checking {len(pairs)} pairs with {args.workers} workers ...")

    rows = [dict(file=w, status=s, check=c, detail=d) for w, s, c, d in coverage]
    totals = defaultdict(Counter)
    jobs = [(e, v, j, n, args.fixed_after) for e, v, j, n in pairs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (est, video, issues, stats) in enumerate(ex.map(_worker, jobs, chunksize=4), 1):
            totals[est]["files"] += 1
            for k, v in stats.items():
                if k.startswith(("json_present", "npz_present")) or k == "frames":
                    totals[est][k] += v
            for s, c, d in issues:
                totals[est][s] += 1
                rows.append(dict(file=f"{est}/{video}", status=s, check=c, detail=d))
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}")

    # group: FAIL before WARN, then by issue type, then by file
    for r in rows:
        r["issue"] = issue_label(r["detail"])
    rows.sort(key=lambda r: (r["status"] != "FAIL", r["check"], r["issue"], r["file"]))
    with open(args.report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["status", "check", "issue", "file", "detail"])
        w.writeheader()
        w.writerows(rows)

    print("\nper estimator (frames with data, json vs npz):")
    for est, t in sorted(totals.items()):
        print(f"  {est}: {t['files']} files, {t['frames']} frames, FAIL={t['FAIL']} WARN={t['WARN']}")
        for key in ARRAY_SPECS:
            j, n = t[f"json_present_{key}"], t[f"npz_present_{key}"]
            print(f"      {key:28} json={j:<9} npz={n:<9}{'' if j == n else '  <-- MISMATCH'}")
    by_issue = Counter((r["status"] != "FAIL", r["status"], r["check"], r["issue"]) for r in rows)
    print("\nissues (number of files):")
    for (_, s, c, issue), n in sorted(by_issue.items()):
        print(f"  {s:4} {c:22} {n:>6}  {issue}")
    n_fail = sum(1 for r in rows if r["status"] == "FAIL")
    print(f"\nreport: {Path(args.report).resolve()}\nRESULT: {'FAIL' if n_fail else 'OK'} ({n_fail} FAIL rows)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
