"""Quaternions for 3D rotations: the algebra the Madgwick filter is built on.

A quaternion is w + xi + yj + zk, stored as a scalar part w and a vector part v = (x, y, z).
A unit quaternion q is a rotation, and a vector x is written as the pure quaternion (0, x):
    q.sandwich(x)    q ⊗ x ⊗ q*   sensor frame -> Earth frame
    q.unsandwich(x)  q* ⊗ x ⊗ q   Earth frame -> sensor frame
"""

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

    @classmethod
    def from_euler(cls, roll, pitch, yaw):
        """Unit quaternion for Euler angles in radians, ZYX order: qz(yaw) ⊗ qy(pitch) ⊗ qx(roll)."""
        return (cls.from_axis_angle((0, 0, 1), yaw)
                * cls.from_axis_angle((0, 1, 0), pitch)
                * cls.from_axis_angle((1, 0, 0), roll))

    def to_euler(self):
        """(roll, pitch, yaw) in radians, ZYX order: the inverse of from_euler.

        Read as turns of the sensor starting from the Earth frame: first yaw about z,
        then pitch about the new y, then roll about the new x. Ranges: roll and yaw in
        [-π, π], pitch in [-π/2, π/2].

        At pitch = ±π/2 (gimbal lock) roll and yaw turn about the same axis and only their
        difference (or sum) is defined: roll is set to 0 and the whole turn goes to yaw.
        """
        q = self.normalize()
        w, x, y, z = q.w, *q.v
        sin_pitch = 2 * (w * y - z * x)
        if abs(sin_pitch) > 1 - 1e-9:  # gimbal lock: the regular formulas lose all precision
            pitch = math.copysign(math.pi / 2, sin_pitch)
            yaw = math.remainder(-2 * math.copysign(1, sin_pitch) * math.atan2(x, w), 2 * math.pi)
            return 0.0, pitch, yaw
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(sin_pitch)
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return roll, pitch, yaw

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
