"""Run the Madgwick filter on the recordings and compare it with the sensor's own orientation.

Usage:

    python run.py                          # every recording, default beta
    python run.py IMU_Data_5 --beta 0.05   # chosen recordings and gain
    python run.py IMU_Data_5 --csv out.csv # also save every sample's estimate and errors

Four measures are reported, in degrees:

    tilt     angle between the "up" direction of the estimate and of the reference, both in
             the sensor frame. It ignores heading, so it is meaningful for every recording.
    full     2·acos(|⟨q_est, q_ref⟩|), the whole rotation between the two. Only for 9-axis
             recordings: without a magnetometer the heading is unobservable, so the filter's
             heading and the reference's can drift apart freely.
    gravity  the reference is the sensor's own estimate, not ground truth, so tilt and full
             can't say which of the two is wrong. When the sensor is nearly still (see
             is_still), the accelerometer points straight at "up", so it is an independent
             check: the mean angle between each orientation's "up" and the accelerometer,
             over the still samples only. Shown for the filter and for the reference.
    euler    the error split by axis: roll, pitch and yaw (ZYX, Quaternion.to_euler) of the
             estimate minus those of the reference, wrapped to ±180°. The mean shows a
             steady offset on one axis, the RMS its size overall. Yaw is only for 9-axis
             recordings, for the same reason as full. Samples where either orientation is
             within 10° of pitch ±90° are left out (see EULER_MAX_PITCH), and the share
             used is shown. The Euler angles come from the quaternions, not from the files'
             Euler columns, which don't match them exactly (see the README).

How the reference is compared (checked on the data, see the README):
    - Its quaternion uses the same convention as the filter (sensor -> Earth, z up):
      reference.unsandwich(up) matches still accelerometer readings to about 1°.
    - Its Earth frame is ENU (x east, y north, z up), while the filter's is x north,
      y west, z up: rotated measurements put magnetic north at +90° in every recording.
      ENU_TO_FILTER turns one frame into the other.

Magnetometer (on by default, see calibration.py):
    - One calibration for the sensor, fitted from every 9-axis recording together. The
      readings come from the sensor already mostly calibrated: the fit finds almost no
      hard-iron offset, but the x axis reads about 6% weak and z about 3% strong.
    - Readings whose calibrated strength is more than --mag-tolerance away from the usual
      field are skipped (IMU_Data_4 has a strong disturbance, up to 446 µT).
    --no-mag-cal turns both off.
"""

import argparse
import csv
import math

import calibration
from load_data import load, recordings
from madgwick import Madgwick
from quaternion import Quaternion

UP = Madgwick.GRAVITY

# Rotation of -90° about z: takes the reference's ENU Earth frame (north on +y) to the
# filter's Earth frame (north on +x). q_filter = ENU_TO_FILTER ⊗ q_reference.
ENU_TO_FILTER = Quaternion(math.sqrt(0.5), (0.0, 0.0, -math.sqrt(0.5)))

# A sample counts as still when the accelerometer reads close to 1 g and the sensor
# barely turns: then the reading is gravity alone, with no motion mixed in.
G = 9.81                  # m/s²
STILL_ACCEL_TOL = 0.5     # m/s² away from G
STILL_GYRO_MAX = 30.0     # °/s

# With --zeta, the gyroscope bias is only updated while the sensor is at rest: stricter
# than "still" above, because the bias is a small rate and must not absorb motion.
BIAS_REST_GYRO = 10.0     # °/s
BIAS_REST_ACCEL = 0.5     # m/s² away from G

# Near pitch ±90° (gimbal lock) roll and yaw turn about almost the same axis: a tiny change
# in orientation can move both by a lot, in opposite directions. Their errors mean nothing
# there, so those samples are left out of the Euler breakdown.
EULER_MAX_PITCH = 80.0    # degrees


def unit(v):
    n = math.hypot(*v)
    return tuple(c / n for c in v)


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def from_rotation_matrix(r):
    """Unit quaternion q with q ⊗ (0, v) ⊗ q* = r · v (Shepperd's method)."""
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        q = (s / 4, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2 * math.sqrt(1 + r[0][0] - r[1][1] - r[2][2])
        q = ((r[2][1] - r[1][2]) / s, s / 4, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s)
    elif r[1][1] > r[2][2]:
        s = 2 * math.sqrt(1 + r[1][1] - r[0][0] - r[2][2])
        q = ((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, s / 4, (r[1][2] + r[2][1]) / s)
    else:
        s = 2 * math.sqrt(1 + r[2][2] - r[0][0] - r[1][1])
        q = ((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4)
    return Quaternion(q[0], q[1:]).normalize()


def initial_orientation(accel, mag=None):
    """Orientation from one still reading, so the filter doesn't start from a guess.

    The rows of the sensor -> Earth rotation matrix are the Earth axes written in sensor
    coordinates: up is the accelerometer direction, west is up × field, north is west × up.
    Without a magnetometer the heading is arbitrary: the sensor's x axis, flattened onto
    the horizontal, is taken as north.
    """
    up = unit(accel)
    if mag is not None:
        west = unit(cross(up, mag))
    else:
        axis = (1.0, 0.0, 0.0) if abs(up[0]) < 0.9 else (0.0, 1.0, 0.0)
        west = unit(cross(up, axis))
    north = cross(west, up)
    return from_rotation_matrix((north, west, up))


def tilt_error(estimate, reference):
    """Degrees between the "up" each orientation predicts in the sensor frame."""
    a, b = estimate.unsandwich(UP).v, reference.unsandwich(UP).v
    dot = sum(x * y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def full_error(estimate, reference):
    """Degrees of the rotation between two orientations; q and -q are the same rotation."""
    dot = abs(estimate.w * reference.w + sum(x * y for x, y in zip(estimate.v, reference.v)))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def euler_error(estimate, reference):
    """Estimate minus reference for (roll, pitch, yaw), in degrees wrapped to ±180°.

    None when either orientation is too close to gimbal lock (see EULER_MAX_PITCH).
    """
    est = [math.degrees(a) for a in estimate.to_euler()]
    ref = [math.degrees(a) for a in reference.to_euler()]
    if max(abs(est[1]), abs(ref[1])) > EULER_MAX_PITCH:
        return None
    return tuple(math.remainder(e - r, 360.0) for e, r in zip(est, ref))


def is_still(sample):
    """True when the accelerometer is measuring gravity alone (see STILL_ACCEL_TOL, STILL_GYRO_MAX)."""
    return (abs(math.hypot(*sample.accel) - G) < STILL_ACCEL_TOL
            and math.degrees(math.hypot(*sample.gyro)) < STILL_GYRO_MAX)


def gravity_error(orientation, accel):
    """Degrees between the "up" an orientation predicts in the sensor frame and the accelerometer."""
    up = orientation.unsandwich(UP).v
    a = unit(accel)
    dot = sum(x * y for x, y in zip(up, a))
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def sensor_calibration(tolerance:float = 0.15):
    """One magnetometer calibration for the sensor, fitted from every 9-axis recording together."""
    readings = []
    for name in recordings():
        rec = load(name)
        if rec.has_mag:
            readings += [s.mag for s in rec[::3]]  # every 3rd sample is plenty, and 3× faster
    return calibration.fit(readings, tolerance)


def run(recording, beta, mag_calibration=None, mag_tolerance=None, zeta=0.0, bias_at_rest=True):
    """Filter a whole recording. Returns one (estimate, reference in the filter's frame) per sample."""
    first = recording[0]
    rest = dict(rest_gyro=math.radians(BIAS_REST_GYRO), rest_accel=BIAS_REST_ACCEL) if bias_at_rest else {}
    f = Madgwick(beta=beta, mag_calibration=mag_calibration, mag_tolerance=mag_tolerance, zeta=zeta, **rest)
    first_mag = first.mag
    if first_mag is not None and mag_calibration is not None:
        first_mag = mag_calibration.apply(first_mag)
    f.quaternion = initial_orientation(first.accel, first_mag)
    results = []
    for s in recording:
        f.approximate(s.gyro, s.accel, s.mag, recording.dt)
        reference = ENU_TO_FILTER * s.reference if s.reference is not None else None
        results.append((f.quaternion, reference))
    return results


def summary(errors):
    """Mean, RMS, 95th percentile and max of a list of errors in degrees."""
    errors = sorted(errors)
    n = len(errors)
    return (sum(errors) / n,
            math.sqrt(sum(e * e for e in errors) / n),
            errors[min(n - 1, int(0.95 * n))],
            errors[-1])


def save_csv(path, recording, results):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample", "time_s",
                    "est_w", "est_x", "est_y", "est_z",
                    "ref_w", "ref_x", "ref_y", "ref_z",
                    "tilt_error_deg", "full_error_deg",
                    "still", "est_gravity_error_deg", "ref_gravity_error_deg",
                    "roll_error_deg", "pitch_error_deg", "yaw_error_deg"])
        for i, ((est, ref), sample) in enumerate(zip(results, recording)):
            still = is_still(sample)
            est_gravity = gravity_error(est, sample.accel) if still else ""
            if ref is None:
                w.writerow([i, i * recording.dt, est.w, *est.v] + [""] * 6 + [int(still), est_gravity, ""] + [""] * 3)
                continue
            full = full_error(est, ref) if recording.has_mag else ""
            ref_gravity = gravity_error(ref, sample.accel) if still else ""
            euler = euler_error(est, ref) or ("", "", "")
            if not recording.has_mag:
                euler = euler[:2] + ("",)  # no magnetometer: the heading isn't comparable
            w.writerow([i, i * recording.dt, est.w, *est.v, ref.w, *ref.v,
                        tilt_error(est, ref), full, int(still), est_gravity, ref_gravity, *euler])


def euler_line(recording, pairs):
    """One row of the Euler table: mean and RMS of each axis's error, and the share of samples used."""
    errors = [e for e in (euler_error(est, ref) for est, ref in pairs) if e is not None]
    line = f"{recording.name:22s}"
    if not errors:
        return line + f"{'no sample outside gimbal lock':>51s}"
    for axis in range(3 if recording.has_mag else 2):
        values = [e[axis] for e in errors]
        line += f"{sum(values) / len(values):11.2f}{math.sqrt(sum(v * v for v in values) / len(values)):6.2f}"
    if not recording.has_mag:
        line += f"{'n/a':>17s}"
    return line + f"{len(errors) / len(pairs):10.0%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="recordings to run (default: all)")
    parser.add_argument("--beta", type=float, default=0.04, help="filter gain in rad/s (default %(default)s)")
    parser.add_argument("--skip", type=float, default=0.0,
                        help="seconds at the start left out of the statistics (default 0)")
    parser.add_argument("--csv", help="save every sample of the (single) recording to this file")
    parser.add_argument("--no-mag-cal", action="store_true",
                        help="use the magnetometer readings as recorded: no calibration, nothing skipped")
    parser.add_argument("--mag-tolerance", type=float, default=0.15,
                        help="skip magnetometer readings whose strength is off by more than this "
                             "fraction of the usual field (default %(default)s; 0 never skips)")
    parser.add_argument("--zeta", type=float, default=0.0,
                        help="gyroscope bias compensation gain in rad/s² (default %(default)s: off). "
                             "On these recordings it doesn't help: the sensor already removes its gyroscope offset")
    parser.add_argument("--bias-anytime", action="store_true",
                        help=f"with --zeta, update the bias at every sample as in Madgwick's paper, not only "
                             f"at rest (under {BIAS_REST_GYRO:g} °/s and within {BIAS_REST_ACCEL:g} m/s² of 1 g)")
    args = parser.parse_args()

    names = args.names or recordings()
    if args.csv and len(names) != 1:
        parser.error("--csv needs exactly one recording")

    mag_cal, mag_tol = None, None
    if not args.no_mag_cal:
        mag_cal = sensor_calibration()
        mag_tol = args.mag_tolerance or None

    print(f"beta = {args.beta} rad/s"
          + (f", zeta = {args.zeta} rad/s² (gyroscope bias compensation, "
             + ("updated at every sample)" if args.bias_anytime
                else f"updated at rest: under {BIAS_REST_GYRO:g} °/s, within {BIAS_REST_ACCEL:g} m/s² of 1 g)")
             if args.zeta else "")
          + (f", first {args.skip:g} s skipped" if args.skip else "")
          + f"; still = |a| within {STILL_ACCEL_TOL:g} m/s² of {G:g} and |ω| under {STILL_GYRO_MAX:g} °/s")
    if mag_cal is None:
        print("magnetometer: readings as recorded (no calibration)")
    else:
        scale = ", ".join(f"{a} ×{mag_cal.matrix[k][k]:.3f}" for k, a in enumerate("xyz"))
        offset = ", ".join(f"{c:+.2f}" for c in mag_cal.offset)
        print(f"magnetometer: calibrated (offset {offset} µT; scale {scale}); field {mag_cal.field_strength:.1f} µT, "
              + (f"readings off by more than {mag_tol:.0%} skipped" if mag_tol else "nothing skipped"))
    print(f"{'':22s} {'tilt error (°)':^30s}  {'full error (°)':^30s}   {'gravity check, mean (°)':^24s}")
    print(f"{'recording':22s}" + f" {'mean':>7s}{'rms':>7s}{'p95':>8s}{'max':>8s}" * 2
          + f"   {'filter':>7s}{'ref':>7s}{'still':>10s}")
    euler_lines = []
    for name in names:
        rec = load(name)
        results = run(rec, args.beta, mag_cal, mag_tol, args.zeta, not args.bias_anytime)
        start = int(round(args.skip / rec.dt))
        pairs = [(e, r) for e, r in results[start:] if r is not None]
        tilt = summary([tilt_error(e, r) for e, r in pairs])
        line = f"{rec.name:22s}" + " {:7.2f}{:7.2f}{:8.2f}{:8.2f}".format(*tilt)
        if rec.has_mag:
            line += " {:7.2f}{:7.2f}{:8.2f}{:8.2f}".format(*summary([full_error(e, r) for e, r in pairs]))
        else:
            line += f" {'no magnetometer: heading n/a':>31s}"

        still = [(e, r, s) for (e, r), s in zip(results[start:], rec.samples[start:])
                 if r is not None and is_still(s)]
        if still:
            est_gravity = sum(gravity_error(e, s.accel) for e, _, s in still) / len(still)
            ref_gravity = sum(gravity_error(r, s.accel) for _, r, s in still) / len(still)
            line += f"   {est_gravity:7.2f}{ref_gravity:7.2f}{len(still):10d}"
        else:
            line += f"   {'–':>7s}{'–':>7s}{0:10d}"
        print(line)
        euler_lines.append(euler_line(rec, pairs))
        if args.csv:
            save_csv(args.csv, rec, results)
            print(f"saved {len(results)} samples to {args.csv}")

    print()
    print(f"{'':22s} {'euler error, estimate − reference (°)':^48s}")
    print(f"{'recording':22s}" + "".join(f"{a + ' mean':>11s}{'rms':>6s}" for a in ("roll", "pitch", "yaw"))
          + f"{'used':>10s}")
    for line in euler_lines:
        print(line)
    print(f"used: samples with both pitches within {EULER_MAX_PITCH:g}° of level (outside gimbal lock)")


if __name__ == "__main__":
    main()
