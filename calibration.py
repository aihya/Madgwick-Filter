"""Magnetometer calibration: hard-iron offset and soft-iron correction, fitted from readings.

A perfect magnetometer turned in every direction traces a sphere centred on zero, whose
radius is the local field strength. Real ones trace an ellipsoid instead:
    hard iron   magnetised parts near the sensor add a constant offset: the centre moves
    soft iron   nearby metal and unequal axis gains stretch the sphere into an ellipsoid

fit() finds that ellipsoid from readings taken in many orientations, and the MagCalibration
it returns maps it back onto a sphere:

    calibrated = matrix · (reading − offset)

Readings far from the typical field strength (a magnet or a laptop passing close by) would
pull the fit off, so fit() leaves them out. The same test, MagCalibration.is_disturbed(),
lets the filter skip such readings while it runs.

Standard library only, like the rest of the project.
"""

import math
import statistics
from dataclasses import dataclass

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class MagCalibration:
    offset: tuple = (0.0, 0.0, 0.0)  # hard-iron offset, in the readings' unit
    matrix: tuple = IDENTITY         # soft-iron correction, 3 × 3, symmetric
    field_strength: float = None     # typical |calibrated reading|, None if unknown

    def apply(self, reading):
        """Calibrated reading: matrix · (reading − offset)."""
        d = [r - o for r, o in zip(reading, self.offset)]
        return tuple(sum(m * c for m, c in zip(row, d)) for row in self.matrix)

    def is_disturbed(self, calibrated, tolerance):
        """True when a calibrated reading's strength is off by more than tolerance (0.15 = 15%)."""
        if self.field_strength is None:
            return False
        return abs(math.hypot(*calibrated) - self.field_strength) > tolerance * self.field_strength


def fit(readings, tolerance:float = 0.15):
    """Fit a MagCalibration to readings taken in as many orientations as possible.

    Readings of all zeros (dropouts) are ignored. Readings whose strength is more than
    `tolerance` away from the median are left out of the fit, then the fit is repeated with
    the same test on the calibrated readings. Raises ValueError when the readings can't
    define an ellipsoid (too few, or not enough different orientations).
    """
    points = [tuple(float(c) for c in r) for r in readings if any(r)]
    if len(points) < 9:
        raise ValueError(f"need at least 9 non-zero readings to fit an ellipsoid, got {len(points)}")

    median = statistics.median(math.hypot(*p) for p in points)
    kept = [p for p in points if abs(math.hypot(*p) - median) <= tolerance * median]
    calibration = _fit_ellipsoid(kept)

    strengths = [math.hypot(*calibration.apply(p)) for p in points]
    median = statistics.median(strengths)
    kept = [p for p, s in zip(points, strengths) if abs(s - median) <= tolerance * median]
    calibration = _fit_ellipsoid(kept)

    field = statistics.median(math.hypot(*calibration.apply(p)) for p in kept)
    return MagCalibration(calibration.offset, calibration.matrix, field)


def _fit_ellipsoid(points):
    """Least-squares ellipsoid through the points, as the calibration that maps it to a sphere.

    The ellipsoid is xᵀAx + gᵀx = 1 with A symmetric (9 unknowns). Its centre is
    c = −½A⁻¹g. Rescaled so that (x − c)ᵀA'(x − c) = 1, the correction is
    matrix = r · √A', with r the radius of the sphere of equal volume, so that the
    calibrated readings keep the original unit.
    """
    if len(points) < 9:
        raise ValueError("too few readings left after removing disturbed ones")
    rows = [(x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z, x, y, z) for x, y, z in points]
    a, b, c, d, e, f, g, h, i = _least_squares(rows, [1.0] * len(rows))
    A = [[a, d, e], [d, b, f], [e, f, c]]
    center = _solve(A, [-g / 2, -h / 2, -i / 2])
    k = 1 + sum(center[r] * A[r][s] * center[s] for r in range(3) for s in range(3))
    A = [[v / k for v in row] for row in A]

    eigenvalues, vectors = _symmetric_eigen(A)
    if min(eigenvalues) <= 0:
        raise ValueError("the readings don't form an ellipsoid: they need to cover many more orientations")
    radius = (eigenvalues[0] * eigenvalues[1] * eigenvalues[2]) ** (-1 / 6)
    matrix = tuple(
        tuple(radius * sum(vectors[r][m] * math.sqrt(eigenvalues[m]) * vectors[s][m] for m in range(3))
              for s in range(3))
        for r in range(3))
    return MagCalibration(tuple(center), matrix)


def _least_squares(rows, rhs):
    """x minimising ‖rows · x − rhs‖, through the normal equations."""
    n = len(rows[0])
    ata = [[sum(row[p] * row[q] for row in rows) for q in range(n)] for p in range(n)]
    atb = [sum(row[p] * y for row, y in zip(rows, rhs)) for p in range(n)]
    return _solve(ata, atb)


def _solve(matrix, rhs):
    """Solve matrix · x = rhs by Gauss-Jordan elimination with partial pivoting."""
    n = len(rhs)
    m = [[float(v) for v in row] + [float(rhs[r])] for r, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-300:
            raise ValueError("the readings don't determine a unique ellipsoid")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                factor = m[r][col] / m[col][col]
                m[r] = [a - factor * b for a, b in zip(m[r], m[col])]
    return [m[r][n] / m[r][r] for r in range(n)]


def _symmetric_eigen(s):
    """Eigenvalues and eigenvectors (as columns) of a symmetric 3 × 3 matrix, by Jacobi rotations."""
    a = [list(row) for row in s]
    v = [[float(r == c) for c in range(3)] for r in range(3)]
    for _ in range(100):
        p, q = max(((r, c) for r in range(3) for c in range(r + 1, 3)), key=lambda rc: abs(a[rc[0]][rc[1]]))
        if abs(a[p][q]) < 1e-15 * max(1.0, abs(a[p][p]), abs(a[q][q])):
            break
        theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        cos, sin = math.cos(theta), math.sin(theta)
        for k in range(3):  # a ← a · J
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = cos * akp - sin * akq, sin * akp + cos * akq
        for k in range(3):  # a ← Jᵀ · a
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = cos * apk - sin * aqk, sin * apk + cos * aqk
        for k in range(3):  # v ← v · J
            vkp, vkq = v[k][p], v[k][q]
            v[k][p], v[k][q] = cos * vkp - sin * vkq, sin * vkp + cos * vkq
    return [a[r][r] for r in range(3)], v
