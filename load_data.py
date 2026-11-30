"""Load the IMU recordings in data/ into a form the filter can use directly.

Each CSV row becomes a Sample:
    gyro       (x, y, z) in rad/s, converted from the files' °/s
    accel      (x, y, z) in m/s², as recorded
    mag        (x, y, z) in µT, as recorded, or None in the "(No Mag)" recordings
    reference  the sensor's own orientation estimate, as a unit Quaternion,
               or None where the recorded one is unusable
    euler      the sensor's own Euler angles (x, y, z) in degrees, as recorded

Usage:

    from load_data import load
    rec = load("IMU_Data_1")
    for s in rec:
        f.approximate(s.gyro, s.accel, s.mag, rec.dt)

Run `python load_data.py` for a summary of every recording.
"""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

try:
    from quaternion import Quaternion  # planned home of the class
except ImportError:
    from madgwick import Quaternion  # where the class lives for now

DATA_DIR = Path(__file__).resolve().parent / "data"

# Seconds between samples. The files don't give it, so it was estimated from the data
# with estimate_dt() below: every recording gives 0.00955 to 0.00958 s (about 104.5 Hz).
DT = 0.00957

# A recorded reference quaternion further than this from unit length is treated as
# unusable. Normal rows are within 0.04 of 1; IMU_Data_5.csv has one row near 0.
REFERENCE_NORM_TOLERANCE = 0.1


@dataclass(frozen=True)
class Sample:
    gyro: tuple
    accel: tuple
    mag: tuple | None
    reference: Quaternion | None
    euler: tuple


@dataclass(frozen=True)
class Recording:
    name: str
    samples: list
    dt: float

    @property
    def has_mag(self):
        return self.samples[0].mag is not None

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def recordings():
    """Names of the recordings in data/, e.g. "IMU_Data_1" or "IMU_Data_1(No Mag)"."""
    return sorted(path.stem for path in DATA_DIR.glob("*.csv"))


def load(name, dt:float = DT):
    """Load one recording by name ("IMU_Data_1", with or without ".csv") or by path."""
    path = Path(name)
    if not path.suffix:
        path = path.with_suffix(".csv")
    if not path.exists():
        path = DATA_DIR / path.name
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]  # IMU_Data_1.csv pads its header with spaces
        column = {h: i for i, h in enumerate(header)}
        has_mag = "Mag_x" in column

        def read(row, *names):
            return tuple(float(row[column[n]]) for n in names)

        samples = []
        for row in reader:
            if not row:
                continue
            samples.append(Sample(
                gyro=tuple(math.radians(c) for c in read(row, "Gyro_x", "Gyro_y", "Gyro_z")),
                accel=read(row, "Acc_x", "Acc_y", "Acc_z"),
                mag=read(row, "Mag_x", "Mag_y", "Mag_z") if has_mag else None,
                reference=clean_reference(read(row, "Quat_0", "Quat_1", "Quat_2", "Quat_3")),
                euler=read(row, "Euler_x", "Euler_y", "Euler_z"),
            ))
    return Recording(name=path.stem, samples=samples, dt=dt)


def clean_reference(components):
    """Normalize a recorded (w, x, y, z) quaternion, or return None if it is too far from unit length.

    Quat_0 is the scalar part w. The recorded norms drift between about 0.96 and 1.04.
    """
    w, x, y, z = components
    q = Quaternion(w, (x, y, z))
    if abs(q.norm - 1) > REFERENCE_NORM_TOLERANCE:
        return None
    return q.normalize()


def estimate_dt(recording:Recording, window:int = 20):
    """Estimate the time between samples by comparing the gyroscope with the reference.

    Over a window where the sensor turns steadily about one axis, the reference rotates by
    an angle equal to the sum of the gyroscope's rates times dt. A least-squares fit of
    angle = dt · (sum of rates) over all such windows gives dt. This relies on the
    gyroscope's scale being right (°/s in the files).
    """
    samples = recording.samples
    num = den = 0.0
    for start in range(0, len(samples) - window, window):
        first, last = samples[start].reference, samples[start + window].reference
        if first is None or last is None:
            continue
        rates = [s.gyro for s in samples[start + 1:start + window + 1]]
        summed_rate = sum(math.hypot(*g) for g in rates)  # rad per second of sampling interval
        if summed_rate == 0:
            continue
        # Keep only windows where the rotation axis barely changes: there, the angle
        # turned equals the summed rate times dt
        summed_vector = [sum(g[k] for g in rates) for k in range(3)]
        if math.hypot(*summed_vector) / summed_rate < 0.98:
            continue
        dot = abs(first.w * last.w + sum(a * b for a, b in zip(first.v, last.v)))
        angle = 2 * math.acos(min(1.0, dot))  # q and -q are the same rotation, hence abs
        if math.radians(5) < angle < math.radians(60):
            num += angle * summed_rate
            den += summed_rate ** 2
    if den == 0:
        raise ValueError(f"{recording.name}: no steady turns to estimate dt from")
    return num / den


if __name__ == "__main__":
    print(f"{'recording':22s} {'samples':>7s} {'mag':>4s} {'bad refs':>8s} {'estimated dt':>13s}")
    for name in recordings():
        rec = load(name)
        bad = sum(s.reference is None for s in rec)
        dt = estimate_dt(rec)
        print(f"{rec.name:22s} {len(rec):7d} {'yes' if rec.has_mag else 'no':>4s} {bad:8d} "
              f"{dt:9.5f} s  ({1 / dt:.1f} Hz)")
