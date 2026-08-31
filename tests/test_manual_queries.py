import unittest

import numpy as np
import pandas as pd

from core.ml_engine import (
    query_3d_manual,
    query_gain_manual,
    query_s11_manual,
)


class ManualQueryTests(unittest.TestCase):
    def test_s11_manual_query_predicts_value_and_vswr(self):
        freqs = np.linspace(1.0, 3.0, 30)
        s11 = -8.0 - 12.0 * np.exp(-((freqs - 2.0) ** 2) / 0.05)
        df = pd.DataFrame({"Freq_GHz": freqs, "S11_dB": s11})

        result = query_s11_manual(df, 2.05, include_fig=False)

        self.assertIsNone(result["error"])
        self.assertEqual(result["target_freq"], 2.05)
        self.assertLess(result["predicted_s11"], -8.0)
        self.assertGreater(result["predicted_vswr"], 1.0)
        self.assertFalse(result["is_extrapolated"])

    def test_gain_manual_query_predicts_angle_and_pattern(self):
        angles = np.linspace(0.0, 180.0, 37)
        gain = 7.0 - 0.015 * (angles - 90.0) ** 2
        df = pd.DataFrame({"Angle_deg": angles, "Gain_dBi": gain})

        result = query_gain_manual(df, 92.5, include_fig=False)

        self.assertIsNone(result["error"])
        self.assertEqual(result["target_angle"], 92.5)
        self.assertGreater(result["predicted_gain"], 6.0)
        self.assertGreater(result["peak_gain"], result["avg_gain"])
        self.assertEqual(len(result["pattern_angles"]), 361)
        self.assertEqual(len(result["pattern_gain"]), 361)

    def test_3d_manual_query_predicts_point_and_polar_cut(self):
        freqs = np.linspace(1.0, 3.0, 12)
        angles = np.linspace(0.0, 180.0, 19)
        matrix = np.array([
            4.0 + np.cos(np.radians(angle)) + 0.5 * freqs
            for angle in angles
        ])

        result = query_3d_manual(
            freqs, angles, matrix, target_freq=2.2, target_angle=45.0,
            include_fig=False)

        self.assertIsNone(result["error"])
        self.assertEqual(result["target_freq"], 2.2)
        self.assertEqual(result["target_angle"], 45.0)
        self.assertGreater(result["predicted_magnitude"], 0.0)
        self.assertEqual(len(result["pattern_angles"]), 361)
        self.assertEqual(len(result["pattern_magnitude"]), 361)


if __name__ == "__main__":
    unittest.main()
