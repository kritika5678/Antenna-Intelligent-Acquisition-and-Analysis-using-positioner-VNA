import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QFrame, QLabel

from gui.main_window import MainWindow
from gui.stylesheet import DARK_STYLESHEET, LIGHT_STYLESHEET, STYLESHEET
from gui.tab_insights import InsightsTab
from gui.tab_ml import MLTab
from gui.tab_visualization import VisualizationTab


_APP = None


def app():
    global _APP
    _APP = _APP or QApplication([])
    return _APP


class UILayoutTests(unittest.TestCase):
    def setUp(self):
        app()

    def test_ml_custom_query_controls_have_room_to_click(self):
        tab = MLTab()

        for combo in (tab._s11_combo, tab._gain_combo, tab._s21_combo, tab._3d_combo):
            panel = combo.parentWidget()
            self.assertGreaterEqual(panel.minimumHeight(), 104)
            self.assertGreater(panel.maximumHeight(), 200)

    def test_theme_toggle_switches_between_black_and_white_modes(self):
        window = MainWindow()

        self.assertEqual(window._theme, "dark")
        self.assertIn("#0D1117", DARK_STYLESHEET)
        self.assertIn("#FFFFFF", LIGHT_STYLESHEET)

        window._toggle_theme()
        self.assertEqual(window._theme, "light")
        self.assertIn("Black Mode", window._theme_btn.text())

        window._toggle_theme()
        self.assertEqual(window._theme, "dark")
        self.assertIn("White Mode", window._theme_btn.text())

    def test_static_plots_expose_radiation_patterns_directly(self):
        tab = VisualizationTab()
        options = [
            tab._plot_combo.itemText(i)
            for i in range(tab._plot_combo.count())
        ]

        self.assertIn("3D — Radiation Pattern (Polar)", options)
        self.assertIn("3D — Radiation Pattern Surface", options)
        self.assertIn("All Files — Radiation Patterns", options)

    def test_labels_are_transparent_inside_dark_cards(self):
        self.assertIn("QLabel", STYLESHEET)
        self.assertIn("background-color: transparent", STYLESHEET)

    def test_insights_result_text_wraps_and_cards_can_expand(self):
        tab = InsightsTab()
        long_text = (
            "This is a deliberately long engineering recommendation that must "
            "wrap inside the available card width instead of being clipped or "
            "painted as unreadable horizontal bars."
        )
        result = {
            "filename": "example.csv",
            "dtype": "S11",
            "score": 88,
            "classification": "PASS",
            "summary": long_text,
            "n_pass": 1,
            "n_warning": 0,
            "n_fail": 0,
            "classification_detail": {
                "label": "PASS",
                "confidence": 92,
                "reasons": [long_text],
            },
            "findings": [{
                "severity": "INFO",
                "category": "frequency band",
                "message": long_text,
                "recommendation": long_text,
            }],
        }

        tab._display_result(result)

        self.assertTrue(tab._summary_lbl.wordWrap())
        for frame in tab.findChildren(QFrame):
            if frame.objectName() == "card":
                self.assertGreater(frame.maximumHeight(), 200)
        for label in tab.findChildren(QLabel):
            if long_text[:20] in label.text():
                self.assertTrue(label.wordWrap())
            if label.text().startswith("💡"):
                self.assertGreaterEqual(label.minimumHeight(), 30)


if __name__ == "__main__":
    unittest.main()
