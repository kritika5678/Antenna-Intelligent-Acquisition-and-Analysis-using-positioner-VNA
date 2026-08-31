import sys
import unittest
from PyQt6.QtWidgets import QApplication, QGraphicsOpacityEffect
from PyQt6.QtCore import QPropertyAnimation

# Ensure we can import from src
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from gui.main_window import MainWindow
from gui.stylesheet import DARK_STYLESHEET, LIGHT_STYLESHEET

class TestUIUX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create QApplication if it doesn't exist
        cls.app = QApplication.instance()
        if cls.app is None:
            cls.app = QApplication(sys.argv)
            
    def test_stylesheet_loading(self):
        """Verify the stylesheets load correctly and contain premium elements"""
        self.assertIn("rgba(56, 189, 248", DARK_STYLESHEET)
        self.assertIn("border-radius: 12px", DARK_STYLESHEET)
        self.assertIn("background: qlineargradient", DARK_STYLESHEET)
        
        self.assertIn("rgba(2, 132, 199", LIGHT_STYLESHEET)
        
    def test_animations_exist(self):
        """Verify the MainWindow creates opacity effects and animations"""
        window = MainWindow()
        
        # Verify the QGraphicsOpacityEffect exists on the stack
        effect = window._stack.graphicsEffect()
        self.assertIsInstance(effect, QGraphicsOpacityEffect)
        
        # Trigger navigation to see if animation initializes correctly
        window._navigate("visualization")
        
        # Check if animation attribute was created
        self.assertTrue(hasattr(window, "_anim"))
        self.assertIsInstance(window._anim, QPropertyAnimation)
        
        # Check animation parameters
        self.assertEqual(window._anim.duration(), 250)
        self.assertEqual(window._anim.startValue(), 0.0)
        self.assertEqual(window._anim.endValue(), 1.0)
        
    def tearDown(self):
        pass

if __name__ == '__main__':
    unittest.main()
