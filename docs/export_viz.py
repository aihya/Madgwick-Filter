"""Export every recording for the error-timeline web page: chart buckets, playback frames, summary.

The page reads one JSON file per recording plus recordings.json (the index) from its
data/ folder. Every number is computed with run.py's functions, so the page and
run.py report the same results.

Usage (from any directory):

    python docs/export_viz.py                         # default: docs/viz/data, beta 0.04
    python docs/export_viz.py --out some/dir --beta 0.05

Output per recording (<slug>.json):
    summary  means, gravity check, Euler breakdown, magnetometer details
    buckets  one row per 0.5 s for the charts: [t, tilt mean/min/max, full mean/min/max,
             gyro mean/max, |accel| min/mean/max, gravity filter/reference/count,
             roll/pitch/yaw error]
    frames   every 10th sample for the 3D playback: [t, estimate wxyz, reference wxyz,
             tilt, full, [roll, pitch, yaw] error]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from load_data import load, recordings
from quaternion import Quaternion
from run import (run, tilt_error, full_error, euler_error, is_still, gravity_error, sensor_calibration,
                 EULER_MAX_PITCH)

BUCKET_S = 0.5
FRAME_STEP = 10
CLIP = 39.2


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def heading(q):
    """Direction of the sensor's x axis on the horizontal, in radians (Earth frame)."""
    x = q.sandwich(Quaternion(0.0, (1.0, 0.0, 0.0)))
    return math.atan2(x.y, x.x)


def export(name, out, beta, mag_cal, mag_tol):
    rec = load(name)
    results = run(rec, beta, mag_cal, mag_tol)
    dt = rec.dt
    axes = 3 if rec.has_mag else 2  # without a magnetometer the yaw isn't comparable
    # Per-sample (roll, pitch, yaw) error, estimate − reference, None near gimbal lock or
    # without a reference: exactly run.py's euler_error
    eulers = [euler_error(e, r) if r is not None else None for e, r in results]

    # 6-axis: heading is unobservable for both, so turn the reference about the vertical
    # to start with the filter's heading (display only; tilt is unaffected)
    yaw_fix = None
    if not rec.has_mag:
        first = next(i for i, (_, r) in enumerate(results) if r is not None)
        off = heading(results[first][0]) - heading(results[first][1])
        yaw_fix = Quaternion(math.cos(off / 2), (0.0, 0.0, math.sin(off / 2)))

    n = int(round(BUCKET_S / dt))
    buckets = []
    for s in range(0, len(results), n):
        chunk = results[s:s + n]
        samp = rec.samples[s:s + n]
        eul = [x for x in eulers[s:s + n] if x is not None]
        pairs = [(e, r) for e, r in chunk if r is not None]
        tilt = [tilt_error(e, r) for e, r in pairs]
        full = [full_error(e, r) for e, r in pairs] if rec.has_mag else []
        g = [math.degrees(math.hypot(*x.gyro)) for x in samp]
        a = [math.hypot(*x.accel) for x in samp]
        fe, re_ = [], []
        for (e, r), x in zip(chunk, samp):
            if r is None:
                continue
            if is_still(x):
                fe.append(gravity_error(e, x.accel))
                re_.append(gravity_error(r, x.accel))
        mean = lambda v, d=2: round(sum(v) / len(v), d) if v else None
        buckets.append([round(s * dt, 2),
                        mean(tilt), round(min(tilt), 2) if tilt else None, round(max(tilt), 2) if tilt else None,
                        mean(full), round(min(full), 2) if full else None, round(max(full), 2) if full else None,
                        mean(g, 1), round(max(g), 1),
                        round(min(a), 2), mean(a), round(max(a), 2),
                        mean(fe), mean(re_), len(fe)]
                       + [mean([x[k] for x in eul]) if k < axes else None for k in range(3)])

    frames = []
    for i in range(0, len(results), FRAME_STEP):
        e, r = results[i]
        if r is not None and yaw_fix is not None:
            r = yaw_fix * r
        frames.append([round(i * dt, 3),
                       [round(c, 4) for c in (e.w, *e.v)],
                       [round(c, 4) for c in (r.w, *r.v)] if r is not None else None,
                       round(tilt_error(e, r), 1) if r is not None else None,
                       round(full_error(e, r), 1) if (r is not None and rec.has_mag) else None,
                       [round(c, 1) if k < axes else None for k, c in enumerate(eulers[i])] if eulers[i] else None])

    pairs = [(e, r) for e, r in results if r is not None]
    tilt_all = [tilt_error(e, r) for e, r in pairs]
    full_all = [full_error(e, r) for e, r in pairs] if rec.has_mag else []
    # Gravity check, per sample exactly as run.py computes it
    still = [(e, r, x) for (e, r), x in zip(results, rec.samples) if r is not None and is_still(x)]
    # 10-second windows of tilt error, for the "where is it largest" note
    win = int(round(10 / BUCKET_S))
    tens = []
    for s in range(0, len(buckets) - win + 1, win):
        v = [b[1] for b in buckets[s:s + win] if b[1] is not None]
        if v:
            tens.append((buckets[s][0], sum(v) / len(v)))
    worst = max(tens, key=lambda t: t[1])
    best = min(tens, key=lambda t: t[1])
    axis_max = max(max(abs(c) for c in x.accel) for x in rec)
    clipped = sum(any(abs(c) >= CLIP for c in x.accel) for x in rec)
    mag_skipped = (sum(any(x.mag) and mag_cal.is_disturbed(mag_cal.apply(x.mag), mag_tol) for x in rec)
                   if rec.has_mag and mag_cal is not None and mag_tol else 0)

    used = [x for x in eulers if x is not None]
    euler = {
        "mean": [round(sum(x[k] for x in used) / len(used), 2) if k < axes else None for k in range(3)],
        "rms": [round(math.sqrt(sum(x[k] ** 2 for x in used) / len(used)), 2) if k < axes else None for k in range(3)],
        "used": round(len(used) / len(pairs), 3),
        "max_pitch": EULER_MAX_PITCH,
    }

    summary = {
        "name": rec.name, "slug": slug(rec.name), "has_mag": rec.has_mag, "beta": beta,
        "mag_cal": mag_cal is not None, "mag_tolerance": mag_tol, "mag_skipped": mag_skipped,
        "mag_scale": [round(mag_cal.matrix[k][k], 3) for k in range(3)] if mag_cal else None,
        "mag_field": round(mag_cal.field_strength, 1) if mag_cal else None,
        "samples": len(rec), "duration": round(len(rec) * dt, 1),
        "tilt_mean": round(sum(tilt_all) / len(tilt_all), 1),
        "full_mean": round(sum(full_all) / len(full_all), 1) if full_all else None,
        "still_n": len(still),
        "still_s": round(len(still) * dt, 1),
        "still_filter": round(sum(gravity_error(e, x.accel) for e, _, x in still) / len(still), 1) if still else None,
        "still_ref": round(sum(gravity_error(r, x.accel) for _, r, x in still) / len(still), 1) if still else None,
        "peak_gyro": round(max(b[8] for b in buckets)),
        "axis_acc_max": round(axis_max, 1),
        "clipped": clipped,
        "worst10": [worst[0], round(worst[1], 1)],
        "best10": [best[0], round(best[1], 1)],
        "euler": euler,
    }
    data = {"summary": summary, "buckets": buckets, "frames": frames}
    (out / f"{summary['slug']}.json").write_text(json.dumps(data, separators=(",", ":")))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "viz" / "data",
                        help="output folder (default: docs/viz/data)")
    parser.add_argument("--beta", type=float, default=0.04, help="filter gain in rad/s (default %(default)s)")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    mag_cal, mag_tol = sensor_calibration(), 0.15  # same defaults as run.py
    index = [export(name, args.out, args.beta, mag_cal, mag_tol) for name in recordings()]
    (args.out / "recordings.json").write_text(json.dumps(index, separators=(",", ":")))
    for s in index:
        print(f"{s['name']:22s} tilt {s['tilt_mean']:5.1f}  full {str(s['full_mean']):>5s}  "
              f"still {s['still_n']:3d} (filter {s['still_filter']}, ref {s['still_ref']})  "
              f"euler rms {s['euler']['rms']} used {s['euler']['used']:.0%}")
    print(f"wrote {len(index) + 1} files to {args.out}")


if __name__ == "__main__":
    main()
