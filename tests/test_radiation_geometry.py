import unittest

import numpy as np

from core.radiation import (
    normalize_pattern_radius,
    resample_gain_cuts,
    spherical_surface_from_cuts,
    surface_from_1d_pattern,
)


class RadiationGeometryTests(unittest.TestCase):
    def test_normalize_pattern_radius_keeps_values_positive(self):
        gain = np.array([-20.0, -10.0, 0.0])

        radius = normalize_pattern_radius(gain, floor_db=-30.0)

        np.testing.assert_allclose(radius, np.array([10.0, 20.0, 30.0]))
        self.assertGreater(radius.min(), 0.0)

    def test_spherical_surface_from_cuts_builds_3d_coordinates(self):
        azimuth = np.array([0.0, 90.0, 180.0])
        elevation = np.array([-30.0, 0.0, 30.0])
        gain = np.array([
            [1.0, 2.0, 1.0],
            [2.0, 4.0, 2.0],
            [1.0, 2.0, 1.0],
        ])

        x, y, z, radius = spherical_surface_from_cuts(
            azimuth, elevation, gain)

        self.assertEqual(x.shape, (3, 3))
        self.assertEqual(y.shape, (3, 3))
        self.assertEqual(z.shape, (3, 3))
        self.assertEqual(radius.shape, (3, 3))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(np.isfinite(z).all())

    def test_surface_from_1d_pattern_revolves_gain_cut(self):
        angle = np.linspace(0.0, 180.0, 19)
        gain = 6.0 - 0.01 * (angle - 90.0) ** 2

        x, y, z, radius = surface_from_1d_pattern(angle, gain, n_phi=25)

        self.assertEqual(x.shape, (19, 25))
        self.assertEqual(y.shape, (19, 25))
        self.assertEqual(z.shape, (19, 25))
        self.assertEqual(radius.shape, (19, 25))
        self.assertGreater(radius.max(), radius.min())

    def test_resample_gain_cuts_densifies_sparse_measurements(self):
        azimuth = np.array([0.0, 120.0, 240.0, 360.0])
        elevation = np.array([-10.0, 0.0, 10.0])
        gain = np.array([
            [1.0, 4.0, 1.0],
            [2.0, 5.0, 2.0],
            [1.0, 3.0, 1.0],
            [1.0, 4.0, 1.0],
        ])

        new_az, new_el, resampled = resample_gain_cuts(
            azimuth, elevation, gain, n_azimuth=13, n_elevation=9)

        self.assertEqual(resampled.shape, (13, 9))
        self.assertEqual(len(new_az), 13)
        self.assertEqual(len(new_el), 9)
        self.assertAlmostEqual(new_az[0], 0.0)
        self.assertAlmostEqual(new_az[-1], 360.0)
        self.assertGreater(resampled.max(), resampled.min())


if __name__ == "__main__":
    unittest.main()
