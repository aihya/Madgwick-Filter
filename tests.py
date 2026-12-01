"""Unit tests for the Quaternion and Madgwick classes.

Run from the repository root with either of:

    python -m unittest tests -v
    python tests.py

Floating-point results are compared with a tolerance (TOL), never with ==,
because values like 1/30 can't be represented exactly (see q * q.inverse).
"""

import math
import unittest

from quaternion import Quaternion

from madgwick import Madgwick

TOL = 1e-12

# A few quaternions used by several tests: integer ones, a unit one, and a
# real orientation taken from the first row of data/IMU_Data_1(No Mag).csv.
SAMPLES = [
    (1, 2, 3, 4),
    (4, 3, 2, 1),
    (0.5, -0.5, 0.5, -0.5),
    (-2.5, 0.0, 1.25, -3.0),
    (-0.99884, -0.00787354, -0.0298462, 0.0371704),
]


def components(q):
    return (q.w, q.x, q.y, q.z)


def quat(c):
    """Build a Quaternion from a (w, x, y, z) tuple: Quaternion(w, (x, y, z))."""
    return Quaternion(c[0], tuple(c[1:]))


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0])


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def rotate(q, vector):
    """Rotate a 3D vector by a unit quaternion: q ⊗ (0, v) ⊗ q*."""
    return (q * Quaternion(0, tuple(vector)) * q.conjugate).v


def about_axis(axis, angle_deg):
    """Unit quaternion for a rotation of angle_deg around a unit axis."""
    half = math.radians(angle_deg) / 2
    return Quaternion(math.cos(half), tuple(math.sin(half) * a for a in axis))


class QuaternionTestCase(unittest.TestCase):

    def assertQuatAlmostEqual(self, q, expected, tol=TOL):
        """Compare a Quaternion with another one or with a (w, x, y, z) tuple."""
        if isinstance(expected, Quaternion):
            expected = components(expected)
        got = components(q)
        if not all(math.isclose(a, b, abs_tol=tol) for a, b in zip(got, expected)):
            self.fail(f"{got} != {tuple(expected)} (tolerance {tol})")

    def assertVecAlmostEqual(self, v, expected, tol=TOL):
        if not all(math.isclose(a, b, abs_tol=tol) for a, b in zip(v, expected)):
            self.fail(f"{tuple(v)} != {tuple(expected)} (tolerance {tol})")


class TestConstruction(QuaternionTestCase):

    def test_components_are_stored_in_order(self):
        q = Quaternion(1, (2, 3, 4))
        self.assertEqual(components(q), (1.0, 2.0, 3.0, 4.0))

    def test_components_are_converted_to_float(self):
        q = Quaternion(1, (2, 3, 4))
        for value in components(q):
            self.assertIsInstance(value, float)

    def test_default_is_zero_quaternion(self):
        self.assertEqual(components(Quaternion()), (0.0, 0.0, 0.0, 0.0))

    def test_w_and_v_are_given_separately(self):
        q = Quaternion(0.5, (1.5, -2.0, 3.25))
        self.assertEqual(components(q), (0.5, 1.5, -2.0, 3.25))

    def test_v_is_the_vector_part(self):
        self.assertEqual(Quaternion(1, (2, 3, 4)).v, (2.0, 3.0, 4.0))


class TestHamiltonProduct(QuaternionTestCase):

    def setUp(self):
        self.one = Quaternion(1, (0, 0, 0))
        self.i = Quaternion(0, (1, 0, 0))
        self.j = Quaternion(0, (0, 1, 0))
        self.k = Quaternion(0, (0, 0, 1))

    def test_squares_of_basis_elements_are_minus_one(self):
        for name, e in (("i", self.i), ("j", self.j), ("k", self.k)):
            with self.subTest(name):
                self.assertQuatAlmostEqual(e * e, (-1, 0, 0, 0))

    def test_ijk_is_minus_one(self):
        self.assertQuatAlmostEqual(self.i * self.j * self.k, (-1, 0, 0, 0))

    def test_cyclic_products(self):
        self.assertQuatAlmostEqual(self.i * self.j, self.k)
        self.assertQuatAlmostEqual(self.j * self.k, self.i)
        self.assertQuatAlmostEqual(self.k * self.i, self.j)

    def test_reversed_products_flip_sign(self):
        self.assertQuatAlmostEqual(self.j * self.i, (0, 0, 0, -1))
        self.assertQuatAlmostEqual(self.k * self.j, (0, -1, 0, 0))
        self.assertQuatAlmostEqual(self.i * self.k, (0, 0, -1, 0))

    def test_known_product(self):
        # Worked out by hand from the Hamilton product formula.
        p = Quaternion(1, (2, 3, 4)) * Quaternion(5, (6, 7, 8))
        self.assertQuatAlmostEqual(p, (-60, 12, 30, 24))

    def test_identity_is_neutral_on_both_sides(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                q = quat(s)
                self.assertQuatAlmostEqual(q * self.one, s)
                self.assertQuatAlmostEqual(self.one * q, s)

    def test_product_is_not_commutative(self):
        q, p = Quaternion(1, (2, 3, 4)), Quaternion(5, (6, 7, 8))
        self.assertNotEqual(components(q * p), components(p * q))

    def test_product_is_associative(self):
        q, p, r = (quat(s) for s in SAMPLES[:3])
        self.assertQuatAlmostEqual((q * p) * r, q * (p * r))

    def test_pure_quaternions_give_dot_and_cross_product(self):
        # (0, u) ⊗ (0, v) = (−u·v, u×v)
        u, v = (1.0, -2.0, 0.5), (3.0, 0.25, -1.0)
        p = Quaternion(0, tuple(u)) * Quaternion(0, tuple(v))
        self.assertQuatAlmostEqual(p, (-dot(u, v), *cross(u, v)))

    def test_norm_of_product_is_product_of_norms(self):
        q, p = quat(SAMPLES[0]), quat(SAMPLES[3])
        self.assertAlmostEqual((q * p).norm, q.norm * p.norm, places=10)

    def test_operands_are_not_modified(self):
        q, p = Quaternion(1, (2, 3, 4)), Quaternion(5, (6, 7, 8))
        q * p
        self.assertEqual(components(q), (1, 2, 3, 4))
        self.assertEqual(components(p), (5, 6, 7, 8))


class TestScalarOperations(QuaternionTestCase):

    def test_multiply_by_scalar_on_the_right(self):
        self.assertQuatAlmostEqual(Quaternion(1, (2, 3, 4)) * 2, (2, 4, 6, 8))

    def test_multiply_by_scalar_on_the_left(self):
        self.assertQuatAlmostEqual(2 * Quaternion(1, (2, 3, 4)), (2, 4, 6, 8))

    def test_multiply_by_float(self):
        self.assertQuatAlmostEqual(0.5 * Quaternion(1, (2, 3, 4)), (0.5, 1, 1.5, 2))

    def test_scalar_then_quaternion_product(self):
        # The form used by the filter's prediction step: ½ · q ⊗ (0, ω).
        q, omega = Quaternion(1, (0, 0, 0)), Quaternion(0, (2, 4, 6))
        self.assertQuatAlmostEqual(0.5 * q * omega, (0, 1, 2, 3))

    def test_divide_by_scalar(self):
        self.assertQuatAlmostEqual(Quaternion(2, (4, 6, 8)) / 2, (1, 2, 3, 4))

    def test_divide_by_zero_raises(self):
        with self.assertRaises(ZeroDivisionError):
            Quaternion(1, (2, 3, 4)) / 0

    def test_scalar_operations_do_not_modify_the_operand(self):
        q = Quaternion(1, (2, 3, 4))
        q * 2
        2 * q
        q / 2
        self.assertEqual(components(q), (1, 2, 3, 4))

    def test_unsupported_types_raise_type_error(self):
        q = Quaternion(1, (2, 3, 4))
        with self.assertRaises(TypeError):
            q * "2"
        with self.assertRaises(TypeError):
            "2" * q
        with self.assertRaises(TypeError):
            q / "2"


class TestAddition(QuaternionTestCase):

    def test_adds_component_by_component(self):
        p = Quaternion(1, (2, 3, 4)) + Quaternion(5, (6, 7, 8))
        self.assertQuatAlmostEqual(p, (6, 8, 10, 12))

    def test_addition_is_commutative(self):
        q, p = Quaternion(1, (2, 3, 4)), Quaternion(-2.5, (0, 1.25, -3))
        self.assertQuatAlmostEqual(q + p, p + q)

    def test_operands_are_not_modified(self):
        q, p = Quaternion(1, (2, 3, 4)), Quaternion(5, (6, 7, 8))
        q + p
        self.assertEqual(components(q), (1, 2, 3, 4))
        self.assertEqual(components(p), (5, 6, 7, 8))

    def test_adding_a_number_raises_type_error(self):
        with self.assertRaises(TypeError):
            Quaternion(1, (2, 3, 4)) + 1


class TestConjugate(QuaternionTestCase):

    def test_negates_the_vector_part(self):
        self.assertQuatAlmostEqual(Quaternion(1, (2, 3, 4)).conjugate, (1, -2, -3, -4))

    def test_conjugate_twice_gives_back_the_quaternion(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                self.assertQuatAlmostEqual(quat(s).conjugate.conjugate, s)

    def test_conjugate_of_product_reverses_the_order(self):
        # (q ⊗ p)* = p* ⊗ q*
        q, p = quat(SAMPLES[0]), quat(SAMPLES[3])
        self.assertQuatAlmostEqual((q * p).conjugate, p.conjugate * q.conjugate)

    def test_product_with_conjugate_is_norm_squared(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                q = quat(s)
                self.assertQuatAlmostEqual(q * q.conjugate, (q.norm_squared, 0, 0, 0))

    def test_does_not_modify_the_quaternion(self):
        q = Quaternion(1, (2, 3, 4))
        q.conjugate
        self.assertEqual(components(q), (1, 2, 3, 4))


class TestNorm(QuaternionTestCase):

    def test_norm_squared(self):
        self.assertEqual(Quaternion(1, (2, 3, 4)).norm_squared, 30)

    def test_norm(self):
        self.assertAlmostEqual(Quaternion(1, (2, 3, 4)).norm, math.sqrt(30), places=12)

    def test_norm_of_negative_components(self):
        self.assertAlmostEqual(Quaternion(-1, (-2, -3, -4)).norm, math.sqrt(30), places=12)

    def test_basis_elements_have_unit_norm(self):
        for e in ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)):
            with self.subTest(e=e):
                self.assertEqual(quat(e).norm, 1.0)

    def test_zero_quaternion_has_zero_norm(self):
        self.assertEqual(Quaternion().norm, 0.0)

    def test_conjugate_has_the_same_norm(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                q = quat(s)
                self.assertAlmostEqual(q.conjugate.norm, q.norm, places=12)


class TestInverse(QuaternionTestCase):

    def test_known_inverse(self):
        self.assertQuatAlmostEqual(Quaternion(1, (2, 3, 4)).inverse,
                                   (1 / 30, -2 / 30, -3 / 30, -4 / 30))

    def test_product_with_inverse_is_identity(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                q = quat(s)
                self.assertQuatAlmostEqual(q * q.inverse, (1, 0, 0, 0))
                self.assertQuatAlmostEqual(q.inverse * q, (1, 0, 0, 0))

    def test_inverse_of_unit_quaternion_is_its_conjugate(self):
        q = Quaternion(0.5, (-0.5, 0.5, -0.5))
        self.assertQuatAlmostEqual(q.inverse, q.conjugate)

    def test_inverse_of_product_reverses_the_order(self):
        # (q ⊗ p)⁻¹ = p⁻¹ ⊗ q⁻¹
        q, p = quat(SAMPLES[0]), quat(SAMPLES[3])
        self.assertQuatAlmostEqual((q * p).inverse, p.inverse * q.inverse)

    def test_zero_quaternion_has_no_inverse(self):
        with self.assertRaises(ZeroDivisionError):
            Quaternion().inverse


class TestRotation(QuaternionTestCase):
    """Rotating vectors with q ⊗ (0, v) ⊗ q*, using only the class's operations."""

    def test_quarter_turn_about_z_maps_x_to_y(self):
        q = about_axis((0, 0, 1), 90)
        self.assertVecAlmostEqual(rotate(q, (1, 0, 0)), (0, 1, 0))

    def test_quarter_turn_about_x_maps_y_to_z(self):
        q = about_axis((1, 0, 0), 90)
        self.assertVecAlmostEqual(rotate(q, (0, 1, 0)), (0, 0, 1))

    def test_vector_on_the_axis_is_unchanged(self):
        q = about_axis((0, 0, 1), 37)
        self.assertVecAlmostEqual(rotate(q, (0, 0, 2.5)), (0, 0, 2.5))

    def test_rotation_preserves_length(self):
        q = about_axis((1 / math.sqrt(3),) * 3, 123)
        v = (0.3, -1.2, 2.0)
        self.assertAlmostEqual(math.dist(rotate(q, v), (0, 0, 0)),
                               math.dist(v, (0, 0, 0)), places=12)

    def test_composing_two_quarter_turns_gives_a_half_turn(self):
        q = about_axis((0, 0, 1), 90)
        self.assertVecAlmostEqual(rotate(q * q, (1, 0, 0)), (-1, 0, 0))

    def test_q_and_minus_q_give_the_same_rotation(self):
        q = about_axis((0, 1, 0), 60)
        v = (1, 2, 3)
        self.assertVecAlmostEqual(rotate(q, v), rotate(-1 * q, v))

    def test_inverse_undoes_the_rotation(self):
        q = about_axis((0, 1 / math.sqrt(2), 1 / math.sqrt(2)), 75)
        v = (0.5, -1.0, 2.0)
        self.assertVecAlmostEqual(rotate(q.inverse, rotate(q, v)), v)


class TestSandwich(QuaternionTestCase):
    """q.sandwich(p) = q ⊗ p ⊗ q*, the product that rotates p by q."""

    def test_quarter_turn_about_z_maps_x_to_y(self):
        q = about_axis((0, 0, 1), 90)
        self.assertQuatAlmostEqual(q.sandwich(Quaternion(0, (1, 0, 0))), (0, 0, 1, 0))

    def test_matches_the_written_out_product(self):
        for s, t in zip(SAMPLES, reversed(SAMPLES)):
            with self.subTest(q=s, p=t):
                q, p = quat(s), quat(t)
                self.assertQuatAlmostEqual(q.sandwich(p), q * p * q.conjugate, tol=1e-9)

    def test_identity_leaves_the_argument_unchanged(self):
        p = Quaternion(0, (0.3, -1.2, 2.0))
        self.assertQuatAlmostEqual(Quaternion(1, (0, 0, 0)).sandwich(p), p)

    def test_operands_are_not_modified(self):
        q, p = about_axis((0, 1, 0), 40), Quaternion(0, (1, 2, 3))
        before = (components(q), components(p))
        q.sandwich(p)
        self.assertEqual((components(q), components(p)), before)

    def test_non_quaternion_argument_raises_type_error(self):
        sandwich = Quaternion(1, (0, 0, 0)).sandwich  # a method, so fetching it must work
        with self.assertRaises(TypeError):
            sandwich((1, 2, 3))


# The tests below cover operations the filter will need but that the class
# doesn't have yet. Each one is skipped until the method exists, then runs
# automatically. They assume the same style as the rest of the class: the
# operation returns a new Quaternion and leaves its operands unchanged.

@unittest.skipUnless(hasattr(Quaternion, "__sub__"), "subtraction not implemented yet")
class TestSubtraction(QuaternionTestCase):

    def test_subtracts_component_by_component(self):
        p = Quaternion(5, (6, 7, 8)) - Quaternion(1, (2, 3, 4))
        self.assertQuatAlmostEqual(p, (4, 4, 4, 4))

    def test_quaternion_minus_itself_is_zero(self):
        q = Quaternion(1, (2, 3, 4))
        self.assertQuatAlmostEqual(q - q, (0, 0, 0, 0))

    def test_operands_are_not_modified(self):
        q, p = Quaternion(5, (6, 7, 8)), Quaternion(1, (2, 3, 4))
        q - p
        self.assertEqual(components(q), (5, 6, 7, 8))
        self.assertEqual(components(p), (1, 2, 3, 4))


@unittest.skipUnless(hasattr(Quaternion, "__neg__"), "negation not implemented yet")
class TestNegation(QuaternionTestCase):

    def test_negates_every_component(self):
        self.assertQuatAlmostEqual(-Quaternion(1, (-2, 3, -4)), (-1, 2, -3, 4))


@unittest.skipUnless(hasattr(Quaternion, "normalize"), "normalize() not implemented yet")
class TestNormalize(QuaternionTestCase):

    def test_result_has_unit_norm(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                self.assertAlmostEqual(quat(s).normalize().norm, 1.0, places=12)

    def test_known_result(self):
        self.assertQuatAlmostEqual(Quaternion(2, (0, 0, 0)).normalize(), (1, 0, 0, 0))
        self.assertQuatAlmostEqual(Quaternion(1, (1, 1, 1)).normalize(), (0.5, 0.5, 0.5, 0.5))

    def test_unit_quaternion_is_unchanged(self):
        self.assertQuatAlmostEqual(Quaternion(0.5, (-0.5, 0.5, -0.5)).normalize(),
                                   (0.5, -0.5, 0.5, -0.5))

    def test_does_not_modify_the_quaternion(self):
        q = Quaternion(1, (2, 3, 4))
        q.normalize()
        self.assertEqual(components(q), (1, 2, 3, 4))

    def test_zero_quaternion_raises(self):
        with self.assertRaises(ZeroDivisionError):
            Quaternion().normalize()


def same_rotation(p, q):
    """True when p and q are the same rotation: q and −q are, so compare |⟨p, q⟩| with 1."""
    p, q = p.normalize(), q.normalize()
    return math.isclose(abs(dot(components(p), components(q))), 1.0, abs_tol=1e-9)


class TestEuler(QuaternionTestCase):
    """from_euler / to_euler: (roll, pitch, yaw) in radians, ZYX order."""

    def test_identity_is_all_zeros(self):
        self.assertVecAlmostEqual(Quaternion(1, (0, 0, 0)).to_euler(), (0, 0, 0))
        self.assertQuatAlmostEqual(Quaternion.from_euler(0, 0, 0), (1, 0, 0, 0))

    def test_each_angle_turns_about_its_own_axis(self):
        for axis, angles in (((1, 0, 0), (0.3, 0, 0)), ((0, 1, 0), (0, 0.3, 0)), ((0, 0, 1), (0, 0, 0.3))):
            with self.subTest(axis=axis):
                q = about_axis(axis, math.degrees(0.3))
                self.assertQuatAlmostEqual(Quaternion.from_euler(*angles), q)
                self.assertVecAlmostEqual(q.to_euler(), angles)

    def test_roll_is_applied_before_yaw(self):
        # Roll 90° takes the sensor's y axis to z, then yaw about z leaves it there. In the
        # other order (yaw, then roll) it would end on −x.
        q = Quaternion.from_euler(math.pi / 2, 0, math.pi / 2)
        self.assertVecAlmostEqual(rotate(q, (0, 1, 0)), (0, 0, 1))

    def test_round_trip_from_angles(self):
        for roll in (-3.0, -1.2, 0.0, 0.7, 3.1):
            for pitch in (-1.5, -0.4, 0.0, 0.9, 1.5):
                for yaw in (-3.1, -0.5, 0.0, 2.0, 3.0):
                    with self.subTest(roll=roll, pitch=pitch, yaw=yaw):
                        angles = Quaternion.from_euler(roll, pitch, yaw).to_euler()
                        self.assertVecAlmostEqual(angles, (roll, pitch, yaw), tol=1e-9)

    def test_round_trip_from_quaternion(self):
        for s in SAMPLES:
            with self.subTest(q=s):
                self.assertTrue(same_rotation(Quaternion.from_euler(*quat(s).to_euler()), quat(s)))

    def test_scale_and_sign_do_not_change_the_angles(self):
        q = quat(SAMPLES[4])
        self.assertVecAlmostEqual((3 * q).to_euler(), q.to_euler())
        self.assertVecAlmostEqual((-q).to_euler(), q.to_euler())

    def test_angles_stay_in_range(self):
        for s in SAMPLES:
            roll, pitch, yaw = quat(s).to_euler()
            self.assertTrue(-math.pi <= roll <= math.pi and -math.pi / 2 <= pitch <= math.pi / 2
                            and -math.pi <= yaw <= math.pi)

    def test_gimbal_lock(self):
        # At pitch ±90° only yaw − roll (or yaw + roll) is defined: roll is reported as 0,
        # and the angles still give back the same rotation.
        for pitch in (math.pi / 2, -math.pi / 2):
            with self.subTest(pitch=pitch):
                q = Quaternion.from_euler(0.4, pitch, 1.1)
                roll, got_pitch, yaw = q.to_euler()
                self.assertEqual(roll, 0.0)
                self.assertAlmostEqual(got_pitch, pitch, places=12)
                self.assertTrue(same_rotation(Quaternion.from_euler(roll, got_pitch, yaw), q))


# ---------------------------------------------------------------------------
# Madgwick filter
# ---------------------------------------------------------------------------

GRAVITY = 9.81  # m/s²; the filter only uses the direction of a reading

# Earth's magnetic field where the sensor is used: pointing north (x) and
# down (−z). Made-up values: only the direction matters.
FIELD = (0.6, 0, -0.8)

# Orientations used by several tests: a roll, a pitch, a yaw, and a mix.
ORIENTATIONS = {
    "roll 20°": about_axis((1, 0, 0), 20),
    "pitch -35°": about_axis((0, 1, 0), -35),
    "yaw 30°": about_axis((0, 0, 1), 30),
    "50° about a tilted axis": about_axis((2 / 3, -1 / 3, 2 / 3), 50),
}


def body_frame(q, vector):
    """What a sensor with orientation q reads for an earth-frame direction.

    This is Rᵀ · vector, with R the rotation matrix of q, written out so that
    it doesn't depend on the class's own products. (The filter computes the
    same thing as q* ⊗ (0, v) ⊗ q.)
    """
    w, x, y, z = components(q)
    r = ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
         (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
         (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))
    return tuple(sum(r[row][col] * vector[row] for row in range(3)) for col in range(3))


def filter_at(q):
    """A Madgwick filter whose current estimate is q.

    The class has no public way to set the estimate yet, so this sets the
    attribute behind the read-only quaternion property directly.
    """
    f = Madgwick()
    f._quaternion = q
    return f


def error_of(directions):
    """f_g or f_b: predicted minus measured, from a (predicted, measured) pair."""
    predicted, measured = directions
    return predicted - measured


class TestGravityDirections(QuaternionTestCase):
    """gravity_directions returns (q* ⊗ (0, 0, 0, 1) ⊗ q, (0, â)): predicted and measured "up".

    Most checks look at f_g, their difference.
    """

    def test_missing_reading_returns_nones(self):
        self.assertEqual(Madgwick().gravity_directions(None), (None, None))

    def test_all_zero_reading_returns_nones(self):
        self.assertEqual(Madgwick().gravity_directions((0, 0, 0)), (None, None))

    def test_level_and_still_gives_no_error(self):
        error = error_of(Madgwick().gravity_directions((0, 0, GRAVITY)))
        self.assertQuatAlmostEqual(error, (0, 0, 0, 0))

    def test_known_error_for_a_20_degree_roll(self):
        # The estimate is level, but the sensor is rolled 20° about x.
        s, c = math.sin(math.radians(20)), math.cos(math.radians(20))
        error = error_of(Madgwick().gravity_directions((0, GRAVITY * s, GRAVITY * c)))
        self.assertQuatAlmostEqual(error, (0, 0, -s, 1 - c))  # (0, 0, −0.342, 0.060)

    def test_size_of_the_reading_does_not_matter(self):
        f = filter_at(ORIENTATIONS["50° about a tilted axis"])
        reading = (0.3, -1.2, 9.5)
        expected = error_of(f.gravity_directions(reading))
        for scale in (0.01, 100):
            with self.subTest(scale=scale):
                scaled = tuple(scale * a for a in reading)
                self.assertQuatAlmostEqual(error_of(f.gravity_directions(scaled)), expected)

    def test_correct_estimate_gives_no_error(self):
        for name, q in ORIENTATIONS.items():
            with self.subTest(name):
                reading = tuple(GRAVITY * a for a in body_frame(q, (0, 0, 1)))
                self.assertQuatAlmostEqual(error_of(filter_at(q).gravity_directions(reading)),
                                           (0, 0, 0, 0))

    def test_does_not_change_the_estimate(self):
        f = filter_at(about_axis((0, 1, 0), 30))
        before = components(f.quaternion)
        f.gravity_directions((1, 2, 3))
        self.assertEqual(components(f.quaternion), before)


class TestMagneticDirections(QuaternionTestCase):
    """magnetic_directions returns (q* ⊗ (0, b) ⊗ q, (0, m̂)): predicted and measured field,
    with h = q ⊗ (0, m̂) ⊗ q* and b = (√(hx² + hy²), 0, hz).

    Most checks look at f_b, their difference.
    """

    def test_missing_reading_returns_nones(self):
        self.assertEqual(Madgwick().magnetic_directions(None), (None, None))

    def test_all_zero_reading_returns_nones(self):
        self.assertEqual(Madgwick().magnetic_directions((0, 0, 0)), (None, None))

    def test_facing_north_gives_no_error(self):
        self.assertQuatAlmostEqual(error_of(Madgwick().magnetic_directions(FIELD)), (0, 0, 0, 0))

    def test_known_error_for_a_90_degree_heading_mistake(self):
        # The estimate faces north, but the sensor sees north along its y axis.
        # b keeps the reading's dip, so the error has no vertical part.
        error = error_of(Madgwick().magnetic_directions((0, 0.6, -0.8)))
        self.assertQuatAlmostEqual(error, (0, 0.6, -0.6, 0))

    def test_size_of_the_reading_does_not_matter(self):
        f = filter_at(ORIENTATIONS["50° about a tilted axis"])
        reading = (0.2, 0.5, -0.4)
        expected = error_of(f.magnetic_directions(reading))
        for scale in (0.01, 50):  # gauss or microtesla, it shouldn't matter
            with self.subTest(scale=scale):
                scaled = tuple(scale * m for m in reading)
                self.assertQuatAlmostEqual(error_of(f.magnetic_directions(scaled)), expected)

    def test_correct_estimate_gives_no_error_whatever_the_dip(self):
        # b is rebuilt from every reading, so the local dip angle doesn't matter:
        # flat (magnetic equator), the field above, and almost vertical.
        for field in ((1, 0, 0), FIELD, (0.2, 0, -0.98)):
            for name, q in ORIENTATIONS.items():
                with self.subTest(field=field, orientation=name):
                    reading = body_frame(q, field)
                    self.assertQuatAlmostEqual(error_of(filter_at(q).magnetic_directions(reading)), (0, 0, 0, 0))

    def test_does_not_change_the_estimate(self):
        f = filter_at(about_axis((0, 1, 0), 30))
        before = components(f.quaternion)
        f.magnetic_directions((1, 2, 3))
        self.assertEqual(components(f.quaternion), before)


class TestApproximateWithoutAccelerometer(QuaternionTestCase):
    """approximate() when the accelerometer reading is missing: gyroscope only.

    These checks hold whatever Δt, β and gyroscope units end up being.
    """

    def test_no_rotation_keeps_the_estimate(self):
        f = Madgwick()
        f.approximate(Gyro=(0, 0, 0), Accel=None)
        self.assertQuatAlmostEqual(f.quaternion, (1, 0, 0, 0))

    def test_magnetometer_is_ignored(self):
        # A magnetometer-only correction tilts the estimate, so without the
        # accelerometer there must be no correction at all, even though this
        # magnetometer reading disagrees with the estimate's heading.
        f = Madgwick()
        f.approximate(Gyro=(0, 0, 0), Accel=None, Mag=(0, 0.6, -0.8))
        self.assertQuatAlmostEqual(f.quaternion, (1, 0, 0, 0))

    def test_estimate_stays_a_unit_quaternion(self):
        f = Madgwick()
        for _ in range(100):
            f.approximate(Gyro=(0.3, -0.2, 0.5), Accel=None)
        self.assertAlmostEqual(f.quaternion.norm, 1.0, places=12)

    def test_turning_about_z_only_changes_the_heading(self):
        f = Madgwick()
        f.approximate(Gyro=(0, 0, 1), Accel=None)
        w, x, y, z = components(f.quaternion)
        self.assertAlmostEqual(x, 0, places=12)
        self.assertAlmostEqual(y, 0, places=12)
        self.assertGreater(z, 0)


# ---------------------------------------------------------------------------
# Magnetometer calibration
# ---------------------------------------------------------------------------

def sphere_directions(n=600):
    """n unit vectors spread evenly over the sphere (Fibonacci lattice)."""
    golden = math.pi * (3 - math.sqrt(5))
    out = []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - z * z)
        out.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    return out


# A distorted magnetometer: soft iron SOFT (symmetric) and hard iron HARD, in a 32 µT field
FIELD_UT = 32.0
SOFT = ((1.10, 0.05, 0.00), (0.05, 0.92, 0.03), (0.00, 0.03, 1.00))
HARD = (5.0, -3.0, 2.0)


def distorted(u):
    true = [FIELD_UT * c for c in u]
    return tuple(sum(SOFT[r][k] * true[k] for k in range(3)) + HARD[r] for r in range(3))


class TestMagCalibration(QuaternionTestCase):
    """calibration.fit() maps an ellipsoid of readings back onto a sphere."""

    def setUp(self):
        import calibration
        self.calibration = calibration
        self.directions = sphere_directions()
        self.readings = [distorted(u) for u in self.directions]

    def assertRecovers(self, cal):
        self.assertVecAlmostEqual(cal.offset, HARD, tol=1e-6)
        strengths = [math.hypot(*cal.apply(r)) for r in self.readings]
        for s in strengths:
            self.assertAlmostEqual(s, cal.field_strength, places=6)
        # With a symmetric soft-iron matrix, the calibrated reading points the true way
        for u, r in zip(self.directions, self.readings):
            c = cal.apply(r)
            n = math.hypot(*c)
            self.assertVecAlmostEqual([x / n for x in c], u, tol=1e-6)

    def test_recovers_offset_and_shape(self):
        self.assertRecovers(self.calibration.fit(self.readings))

    def test_disturbed_readings_are_left_out(self):
        # A magnet passing close by: readings three times too strong
        disturbed = [tuple(3 * c for c in distorted(u)) for u in self.directions[::10]]
        self.assertRecovers(self.calibration.fit(self.readings + disturbed))

    def test_dropouts_are_ignored(self):
        self.assertRecovers(self.calibration.fit(self.readings + [(0, 0, 0)] * 20))

    def test_too_few_readings_raise(self):
        with self.assertRaises(ValueError):
            self.calibration.fit(self.readings[:5])

    def test_readings_from_one_plane_raise(self):
        # Turning only about z: the readings never leave the x-y plane
        flat = [(FIELD_UT * math.cos(a / 10), FIELD_UT * math.sin(a / 10), 0.0) for a in range(100)]
        with self.assertRaises(ValueError):
            self.calibration.fit(flat)

    def test_default_calibration_changes_nothing(self):
        cal = self.calibration.MagCalibration()
        self.assertEqual(cal.apply((1.5, -2.0, 3.0)), (1.5, -2.0, 3.0))
        self.assertFalse(cal.is_disturbed((100.0, 0.0, 0.0), 0.15))

    def test_is_disturbed_uses_the_tolerance(self):
        cal = self.calibration.MagCalibration(field_strength=30.0)
        self.assertFalse(cal.is_disturbed((0.0, 0.0, 34.0), 0.15))  # 13% strong
        self.assertTrue(cal.is_disturbed((0.0, 0.0, 35.0), 0.15))   # 17% strong
        self.assertTrue(cal.is_disturbed((0.0, 25.0, 0.0), 0.15))   # 17% weak


class TestMadgwickWithMagCalibration(QuaternionTestCase):
    """The filter applies the calibration to every magnetometer reading."""

    def setUp(self):
        import calibration
        # Hard iron only: subtract (10, 0, 0); the Earth's field here is 1 unit strong
        self.cal = calibration.MagCalibration(offset=(10.0, 0.0, 0.0), field_strength=1.0)

    def test_reading_is_calibrated_before_use(self):
        f = Madgwick(mag_calibration=self.cal)
        _, measured = f.magnetic_directions((10.6, 0.0, -0.8))
        self.assertQuatAlmostEqual(measured, (0, 0.6, 0, -0.8))

    def test_calibrated_reading_gives_no_error_facing_north(self):
        f = Madgwick(mag_calibration=self.cal)
        self.assertQuatAlmostEqual(error_of(f.magnetic_directions((10.6, 0.0, -0.8))), (0, 0, 0, 0))

    def test_disturbed_reading_is_skipped(self):
        f = Madgwick(mag_calibration=self.cal, mag_tolerance=0.15)
        self.assertEqual(f.magnetic_directions((12.0, 0.0, 0.0)), (None, None))  # 2 units: twice the field

    def test_without_a_tolerance_nothing_is_skipped(self):
        f = Madgwick(mag_calibration=self.cal)
        _, measured = f.magnetic_directions((12.0, 0.0, 0.0))
        self.assertIsNotNone(measured)

    def test_dropout_stays_a_dropout(self):
        # (0, 0, 0) calibrated would be (-10, 0, 0): it must still count as missing
        f = Madgwick(mag_calibration=self.cal)
        self.assertEqual(f.magnetic_directions((0, 0, 0)), (None, None))


class TestGyroBiasCompensation(QuaternionTestCase):
    """With zeta > 0 the filter learns a constant gyroscope bias (Madgwick eq. 47-49)."""

    BIAS = (0.02, -0.015, 0.01)                   # rad/s, about 1.1, -0.9, 0.6 °/s
    LEVEL = (0.0, 0.0, 9.81)                      # accelerometer, sensor lying flat
    NORTH = (0.6 * 32, 0.0, -0.8 * 32)            # magnetometer, sensor facing north

    def run_still(self, f, seconds=120, dt=0.01):
        # The sensor never moves: everything the gyroscope reads is bias
        for _ in range(int(seconds / dt)):
            f.approximate(self.BIAS, self.LEVEL, self.NORTH, dt)
        return f

    def test_off_by_default(self):
        f = self.run_still(Madgwick(beta=0.04), seconds=5)
        self.assertEqual(f.gyro_bias, (0.0, 0.0, 0.0))

    def test_learns_a_constant_bias(self):
        f = self.run_still(Madgwick(beta=0.04, zeta=0.01))
        self.assertVecAlmostEqual(f.gyro_bias, self.BIAS, tol=1e-3)

    def test_estimate_stays_put_once_the_bias_is_learned(self):
        f = self.run_still(Madgwick(beta=0.04, zeta=0.01))
        angle = math.degrees(2 * math.acos(min(1.0, abs(f.quaternion.w))))
        self.assertLess(angle, 0.1)

    def test_bias_is_removed_even_without_a_correction(self):
        # No accelerometer: the bias isn't updated, but the known bias is still subtracted
        f = Madgwick(zeta=0.01)
        f.gyro_bias = self.BIAS
        for _ in range(100):
            f.approximate(self.BIAS, None, None, 0.01)
        self.assertQuatAlmostEqual(f.quaternion, (1, 0, 0, 0))
        self.assertEqual(f.gyro_bias, self.BIAS)


class TestRestOnlyBiasUpdate(QuaternionTestCase):
    """With rest_gyro / rest_accel set, the bias only changes while the sensor is at rest."""

    BIAS = TestGyroBiasCompensation.BIAS
    LEVEL = TestGyroBiasCompensation.LEVEL
    NORTH = TestGyroBiasCompensation.NORTH

    def rest_filter(self):
        return Madgwick(beta=0.04, zeta=0.01, rest_gyro=math.radians(10), rest_accel=0.5)

    def test_learns_the_bias_at_rest(self):
        f = self.rest_filter()
        for _ in range(12000):  # two minutes still: the bias (about 1.5 °/s) is under the 10 °/s limit
            f.approximate(self.BIAS, self.LEVEL, self.NORTH, 0.01)
        self.assertVecAlmostEqual(f.gyro_bias, self.BIAS, tol=1e-3)

    def test_no_update_while_turning(self):
        f = self.rest_filter()
        f.quaternion = about_axis((1, 0, 0), 20)  # tilted, so there is something to correct
        for _ in range(200):
            f.approximate((0.0, 0.0, 1.0), self.LEVEL, self.NORTH, 0.01)  # 57 °/s
        self.assertEqual(f.gyro_bias, (0.0, 0.0, 0.0))

    def test_no_update_while_accelerating(self):
        f = self.rest_filter()
        f.quaternion = about_axis((1, 0, 0), 20)
        for _ in range(200):
            f.approximate(self.BIAS, (0.0, 0.0, 15.0), self.NORTH, 0.01)  # 1.5 g: not at rest
        self.assertEqual(f.gyro_bias, (0.0, 0.0, 0.0))

    def test_rest_is_judged_after_removing_the_known_bias(self):
        # A large known bias alone shouldn't make a still sensor look like it's turning
        f = self.rest_filter()
        f.gyro_bias = (0.3, 0.0, 0.0)  # 17 °/s
        self.assertTrue(f.at_rest((0.3, 0.0, 0.0), self.LEVEL))
        self.assertFalse(f.at_rest((0.0, 0.0, 0.0), self.LEVEL))

    def test_without_limits_every_sample_counts(self):
        f = Madgwick(zeta=0.01)
        self.assertTrue(f.at_rest((5.0, 5.0, 5.0), (0.0, 0.0, 30.0)))


class TestEulerError(QuaternionTestCase):
    """run.euler_error: estimate − reference for (roll, pitch, yaw), in degrees."""

    def setUp(self):
        import run
        self.euler_error = run.euler_error
        self.d = math.radians

    def test_same_orientation_gives_zeros(self):
        q = Quaternion.from_euler(self.d(20), self.d(-30), self.d(100))
        self.assertVecAlmostEqual(self.euler_error(q, q), (0, 0, 0), tol=1e-9)

    def test_each_axis_and_its_sign(self):
        ref = Quaternion.from_euler(self.d(10), self.d(20), self.d(30))
        est = Quaternion.from_euler(self.d(13), self.d(18), self.d(35))
        self.assertVecAlmostEqual(self.euler_error(est, ref), (3, -2, 5), tol=1e-9)

    def test_error_wraps_across_180(self):
        ref = Quaternion.from_euler(0, 0, self.d(179))
        est = Quaternion.from_euler(0, 0, self.d(-179))
        self.assertVecAlmostEqual(self.euler_error(est, ref), (0, 0, 2), tol=1e-9)

    def test_heading_offset_only_moves_yaw(self):
        # A turn about the Earth's vertical changes the heading, not the tilt: what makes
        # roll and pitch comparable in the 6-axis recordings.
        ref = Quaternion.from_euler(self.d(25), self.d(-40), self.d(60))
        est = about_axis((0, 0, 1), 70) * ref
        self.assertVecAlmostEqual(self.euler_error(est, ref), (0, 0, 70), tol=1e-9)

    def test_near_gimbal_lock_is_left_out(self):
        level = Quaternion.from_euler(0, 0, 0)
        steep = Quaternion.from_euler(0, self.d(85), 0)
        self.assertIsNone(self.euler_error(steep, level))
        self.assertIsNone(self.euler_error(level, steep))


if __name__ == "__main__":
    unittest.main()
