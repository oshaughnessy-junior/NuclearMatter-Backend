import unittest

from pressure_window import State, pressure_window


class PressureWindowTests(unittest.TestCase):
    target = State(100, 800, 0.4, 0.2, 30)
    thermal = State(120, 0, 0.5, 0, 20)

    def test_different_entropy_per_baryon(self):
        # Original squared forms, with w_b = 60 and w = 200.
        low, high = pressure_window(self.target, [self.thermal])
        self.assertAlmostEqual(low, 20 + (50**2 - 60**2) / 120)
        self.assertAlmostEqual(high, 20 - (48**2 - 200**2) / 400)

    def test_causal_limit(self):
        # p = a mu_B^2, n_B = 2 a mu_B at T = 0 saturates both bounds.
        cold = State(0, 1000, 0, 0.2, 100)
        dense = State(0, 2000, 0, 0.4, 400)
        self.assertEqual(pressure_window(cold, [dense]), (100, 100))

    def test_intersection_and_empty_window(self):
        for anchors in ([self.target, self.thermal], [self.thermal, self.target]):
            self.assertEqual(pressure_window(self.target, anchors), (30, 30))
        inconsistent = State(100, 800, 0.4, 0.2, 40)
        self.assertEqual(pressure_window(self.target, [self.target, inconsistent]), (40, 30))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            pressure_window(self.target, [])
        with self.assertRaises(ValueError):
            State(0, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            State(100, 800, float("nan"), 0.2, 30)
