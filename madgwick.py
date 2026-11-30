import math

class Quaternion:
    
    def __init__(self, w = 0.0, v:tuple = (0.0, 0.0, 0.0), normalize=False):
        # 'v' is a read-only property (below), built from x, y, z: don't assign it here
        self.w = float(w)
        v = tuple(v)  # a generator can only be read once: collect it before checking the length
        if len(v) != 3:
            raise ValueError(f"v must have exactly 3 components, got {len(v)}")
        self.x, self.y, self.z = (float(c) for c in v)
        if normalize == True:
            n = math.sqrt((self.w ** 2) + sum(_ ** 2 for _ in self.v))
            self.x, self.y, self.z = (_ / n for _ in self.v)
            self.w = self.w / n

    @property
    def v(self):
        return (self.x, self.y, self.z)

    def __repr__(self):
        return f"Quaternion(w={self.w}, v={self.v})"

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return Quaternion(self.w * other, (_ * other for _ in self.v))
        if isinstance(other, Quaternion):
            w, x, y, z = self.w, *self.v
            vw, vx, vy, vz = other.w, *other.v
            return Quaternion(
                (w * vw) - (x * vx) - (y * vy) - (z * vz),  # w
                (
                    (w * vx) + (x * vw) + (y * vz) - (z * vy),  # x
                    (w * vy) - (x * vz) + (y * vw) + (z * vx),  # y
                    (w * vz) + (x * vy) - (y * vx) + (z * vw)   # z
                )
            )
        return NotImplemented

    def __rmul__(self, other):
        if not isinstance(other, (int, float)):
            return NotImplemented
        return Quaternion(other * self.w, (other * _ for _ in self.v))

    def __add__(self, other):
        if not isinstance(other, Quaternion):
            return NotImplemented
        return Quaternion(
            self.w + other.w, (s+o for s, o in zip(self.v, other.v))
        )

    def __neg__(self):
        return Quaternion(-self.w, (-c for c in self.v))

    def __sub__(self, other):
        if not isinstance(other, Quaternion):
            return NotImplemented
        return Quaternion(
            self.w - other.w, (s-o for s, o in zip(self.v, other.v))
        )

    def __truediv__(self, other):
        if not isinstance(other, (int, float)):
            return NotImplemented
        return Quaternion(
            self.w / other, (c / other for c in self.v)
        )

    @property
    def conjugate(self):
        return Quaternion(self.w, (-c for c in self.v))

    @property
    def norm_squared(self):
        c = (self.w, *self.v)
        return math.sumprod(c, c)

    @property
    def norm(self):
        return math.sqrt(self.norm_squared)

    @property
    def inverse(self):
        return self.conjugate / self.norm_squared

    @classmethod
    def from_axis_angle(cls, axis, angle):
        n = math.sqrt(sum(_ ** 2 for _ in axis))
        if n == 0:
            raise ValueError("axis must not be the zero vector")

        # Normalize to unit size
        axis_norm = (_ / n for _ in axis)
        cos = math.cos(angle / 2)
        sin = math.sin(angle / 2)
        return cls(cos, (sin * _ for _ in axis_norm))

    def normalize(self):
        n = self.norm
        if n == 0:
            raise ZeroDivisionError
        return self / self.norm

    def sandwich(self, other:Quaternion):
        """q ⊗ x ⊗ q*: rotate x from the sensor frame to the Earth frame."""
        if not isinstance(other, Quaternion):
            raise TypeError(
                f"sandwich expects a Quaternion, got {type(other).__name__}"
            )
        return self * other * self.conjugate

    def unsandwich(self, other:Quaternion):
        """q* ⊗ x ⊗ q: rotate x from the Earth frame to the sensor frame."""
        if not isinstance(other, Quaternion):
            raise TypeError(
                f"unsandwich expects a Quaternion, got {type(other).__name__}"
            )
        return self.conjugate * other * self

class Madgwick:

    # Earth-frame reference direction the accelerometer reads at rest: up (it measures
    # the push against gravity, not gravity itself)
    GRAVITY = Quaternion(0.0, (0.0, 0.0, 1.0))

    # Strength of gravity in the accelerometer's unit (m/s²), used to tell when the sensor is at rest
    STANDARD_GRAVITY = 9.81

    def __init__(self, beta:float = 0.1, mag_calibration = None, mag_tolerance:float = None, zeta:float = 0.0,
                 rest_gyro:float = None, rest_accel:float = None):
        # beta: how hard the accelerometer and magnetometer pull the estimate back,
        # in rad/s (Madgwick eq. 50). 0.1 is the default in Madgwick's own code.
        # mag_calibration: a calibration.MagCalibration applied to every magnetometer reading,
        # or None to use the readings as they are.
        # mag_tolerance: with a calibration that knows the field strength, a reading whose
        # strength is off by more than this fraction (0.15 = 15%) is treated as disturbed
        # and skipped for that sample (6-axis update). None never skips.
        # zeta: how fast the gyroscope bias estimate follows the correction, in rad/s²
        # (Madgwick eq. 48). 0 turns bias compensation off.
        # rest_gyro, rest_accel: update the bias only while the sensor is at rest, i.e. turning
        # slower than rest_gyro (rad/s, after removing the current bias) and with the
        # accelerometer within rest_accel (m/s²) of STANDARD_GRAVITY. During fast motion the
        # correction is often wrong (clipped accelerometer, disturbed magnetometer), and the
        # bias estimate would absorb those errors. None leaves that condition out; with both
        # None the bias is updated at every sample, as in Madgwick's paper.
        self.beta = beta
        self.mag_calibration = mag_calibration
        self.mag_tolerance = mag_tolerance
        self.zeta = zeta
        self.rest_gyro = rest_gyro
        self.rest_accel = rest_accel
        self.gyro_bias = (0.0, 0.0, 0.0)  # estimated gyroscope bias, rad/s, subtracted from every reading
        self._quaternion = Quaternion(1, (0, 0, 0))

    @property
    def quaternion(self):
        return self._quaternion

    @quaternion.setter
    def quaternion(self, value:Quaternion):
        if not isinstance(value, Quaternion):
            raise TypeError(
                f"quaternion must be a Quaternion, got {type(value).__name__}"
            )
        # Replace the object (never edit the old one in place) and keep it a unit quaternion
        self._quaternion = value.normalize()

    def gravity_directions(self, sample:tuple):
        if sample is None or not any(sample):  # all zeros: a dropout, not a direction
            return None, None
        measured = Quaternion(0.0, sample, normalize=True)
        predicted = self.quaternion.unsandwich(self.GRAVITY)
        return predicted, measured

    def magnetic_directions(self, sample:tuple):
        if sample is None or not any(sample):  # all zeros: a dropout, not a direction
            return None, None
        if self.mag_calibration is not None:
            sample = self.mag_calibration.apply(sample)
            if self.mag_tolerance is not None and self.mag_calibration.is_disturbed(sample, self.mag_tolerance):
                return None, None  # a nearby magnet or metal: this reading isn't the Earth's field
        measured = Quaternion(0.0, sample, normalize=True)
        b = self.magnetic_reference(measured)
        predicted = self.quaternion.unsandwich(b)
        return predicted, measured

    def magnetic_reference(self, measured:Quaternion):
        """Earth-frame reference field b = (0, bx, 0, bz) for a normalized reading (Madgwick eq. 45-46).

        The measurement is rotated into the Earth frame, then its horizontal part is
        folded onto the x axis: only the dip is kept, the heading is thrown away.
        """
        h = self.quaternion.sandwich(measured)
        return Quaternion(0.0, (math.hypot(h.x, h.y), 0.0, h.z))

    @staticmethod
    def gravity_jacobian(q:Quaternion):
        """J_g: how f_g changes with each of (w, x, y, z), one row per error component (Madgwick eq. 26)."""
        w, x, y, z = q.w, *q.v
        return (
            (-2 * y,  2 * z, -2 * w, 2 * x),
            ( 2 * x,  2 * w,  2 * z, 2 * y),
            ( 0,     -4 * x, -4 * y, 0),
        )

    @staticmethod
    def magnetic_jacobian(q:Quaternion, b:Quaternion):
        """J_b: how f_b changes with each of (w, x, y, z), with b held fixed (Madgwick eq. 32)."""
        w, x, y, z = q.w, *q.v
        bx, bz = b.x, b.z
        return (
            (-2 * bz * y,               2 * bz * z,               -4 * bx * y - 2 * bz * w, -4 * bx * z + 2 * bz * x),
            (-2 * bx * z + 2 * bz * x,  2 * bx * y + 2 * bz * w,   2 * bx * x + 2 * bz * z, -2 * bx * w + 2 * bz * y),
            ( 2 * bx * y,               2 * bx * z - 4 * bz * x,   2 * bx * w - 4 * bz * y,  2 * bx * x),
        )

    @staticmethod
    def gradient(jacobian, error:Quaternion):
        """Jᵀ · f, the gradient of ½‖f‖², as a Quaternion so it can be combined with q̇ (Madgwick eq. 20)."""
        f = error.v  # the w part of an error between two pure quaternions is always 0
        w, x, y, z = (sum(row[col] * f_i for row, f_i in zip(jacobian, f)) for col in range(4))
        return Quaternion(w, (x, y, z))

    def at_rest(self, gyro:tuple, accel:tuple):
        """True when the bias may be updated: the rest_gyro and rest_accel conditions that are set both hold."""
        if self.rest_gyro is not None:
            rate = math.hypot(*(g - b for g, b in zip(gyro, self.gyro_bias)))
            if rate >= self.rest_gyro:
                return False
        if self.rest_accel is not None:
            if accel is None or abs(math.hypot(*accel) - self.STANDARD_GRAVITY) >= self.rest_accel:
                return False
        return True

    def approximate(self, Gyro:tuple, Accel:tuple = None, Mag:tuple = None, dt:float = 0.01):
        q = self.quaternion

        # Correction direction: the normalized gradient of the error, or None when there is
        # nothing to correct with (no accelerometer) or nothing to correct (zero gradient)
        correction = None
        grv_predicted, grv_measured = self.gravity_directions(Accel)
        if grv_predicted is not None:
            grv_error = grv_predicted - grv_measured
            step = self.gradient(self.gravity_jacobian(q), grv_error)
            mag_predicted, mag_measured = self.magnetic_directions(Mag)
            if mag_predicted is not None:
                mag_error = mag_predicted - mag_measured
                b = self.magnetic_reference(mag_measured)
                step = step + self.gradient(self.magnetic_jacobian(q, b), mag_error)
            if step.norm > 0:
                correction = step.normalize()

        # Gyroscope bias (Madgwick eq. 47-49): the correction, turned into an angular rate in
        # the sensor frame (ω_ε = 2 q* ⊗ correction), is the direction the gyroscope is wrong
        # in. Integrated over time it estimates the bias, which is removed from the reading.
        if self.zeta and correction is not None and self.at_rest(Gyro, Accel):
            rate_error = 2 * q.conjugate * correction
            self.gyro_bias = tuple(b + self.zeta * e * dt for b, e in zip(self.gyro_bias, rate_error.v))
        gyro = tuple(g - b for g, b in zip(Gyro, self.gyro_bias))

        q_dot = 0.5 * q * Quaternion(0.0, gyro)  # the gyroscope pure quaternion is not normalized
        if correction is not None:
            q_dot = q_dot - self.beta * correction
        self.quaternion = q + q_dot * dt