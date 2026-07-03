"""
RF Intelligence Platform — Main Window
"""

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QStackedWidget, QStatusBar,
    QSizePolicy, QFrame, QGraphicsOpacityEffect
)
from PyQt6.QtCore import Qt, QPropertyAnimation, QEasingCurve

from gui.stylesheet           import DARK_STYLESHEET, LIGHT_STYLESHEET
from gui.tab_dashboard        import DashboardTab
from gui.tab_upload           import UploadTab
from gui.tab_preprocessing    import PreprocessingTab
from gui.tab_visualization    import VisualizationTab
from gui.tab_interactive_viz  import InteractiveVizTab
from gui.tab_insights         import InsightsTab
from gui.tab_ml               import MLTab
from gui.tab_reports          import ReportsTab
from core.engine              import init_db


NAV_ITEMS = [
    ("dashboard",     "⬛", "Dashboard",       "System overview & KPIs"),
    ("upload",        "📂", "Load Data",        "Import CSV files"),
    ("preprocessing", "⚙️", "Preprocess",       "Clean & normalise data"),
    ("visualization", "📈", "Static Plots",     "Matplotlib quick-view"),
    ("interactive",   "🌐", "Interactive Plots","Plotly — browser charts"),
    ("insights",      "🔍", "Insights",         "Deep analysis & recommendations"),
    ("ml",            "🤖", "ML Analysis",      "S11 · Gain · S21 · 3D models"),
    ("reports",       "📄", "Reports",          "Export PDF / CSV / Excel"),
]


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        init_db()
        self.setWindowTitle("RF Intelligence Platform  v1.0")
        self.resize(1440, 900)
        self.setMinimumSize(1100, 700)
        self._theme = "dark"
        self.setStyleSheet(DARK_STYLESHEET)
        self._active_key  = None
        self._nav_buttons = {}
        self._build_ui()
        self._navigate("dashboard")

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Sidebar ───────────────────────────────────────────
        sidebar = QWidget()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.setSpacing(0)

        logo = QLabel("RF INTEL")
        logo.setObjectName("logo_label")
        sb.addWidget(logo)

        ver = QLabel("Measurement Analysis Platform")
        ver.setObjectName("version_label")
        ver.setWordWrap(True)
        sb.addWidget(ver)

        div = QFrame(); div.setObjectName("divider"); div.setFixedHeight(1)
        sb.addWidget(div)
        sb.addSpacing(8)

        for key, icon, label, tip in NAV_ITEMS:
            btn = QPushButton(f"  {icon}  {label}")
            btn.setObjectName("nav_btn")
            btn.setToolTip(tip)
            btn.setMinimumHeight(42)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _, k=key: self._navigate(k))
            sb.addWidget(btn)
            self._nav_buttons[key] = btn

        sb.addStretch()

        div2 = QFrame(); div2.setObjectName("divider"); div2.setFixedHeight(1)
        sb.addWidget(div2)
        sb.addSpacing(8)

        self._theme_btn = QPushButton("  ◐  White Mode")
        self._theme_btn.setObjectName("nav_btn")
        self._theme_btn.setToolTip("Toggle black/white interface theme")
        self._theme_btn.setMinimumHeight(42)
        self._theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._theme_btn.clicked.connect(self._toggle_theme)
        sb.addWidget(self._theme_btn)

        bottom = QLabel("Pari Chawla\nAntenna Analysis System")
        bottom.setObjectName("muted_small")
        sb.addWidget(bottom)
        layout.addWidget(sidebar)

        # ── Content area ──────────────────────────────────────
        content = QWidget()
        content.setObjectName("content_area")
        cl = QVBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)

        self._page_title    = QLabel()
        self._page_title.setObjectName("page_title")
        self._page_subtitle = QLabel()
        self._page_subtitle.setObjectName("page_subtitle")
        cl.addWidget(self._page_title)
        cl.addWidget(self._page_subtitle)

        self._stack = QStackedWidget()
        self._opacity_effect = QGraphicsOpacityEffect(self._stack)
        self._stack.setGraphicsEffect(self._opacity_effect)
        cl.addWidget(self._stack, 1)
        layout.addWidget(content, 1)

        # ── Build pages ───────────────────────────────────────
        self._pages = {}

        def _add(key, widget, title, subtitle):
            self._stack.addWidget(widget)
            self._pages[key] = (widget, title, subtitle)

        _add("dashboard",     DashboardTab(),
             "Dashboard",      "System overview · live metrics · activity log")

        upload = UploadTab()
        upload.files_updated.connect(self._on_files_updated)
        _add("upload", upload, "Load Data",
             "Import single files, multiple files, or entire folders")

        _add("preprocessing",  PreprocessingTab(),
             "Preprocessing",  "Missing values · outlier removal · smoothing · normalisation")

        _add("visualization",  VisualizationTab(),
             "Static Plots",   "Quick matplotlib views — S11, Gain, 3D heatmap, polar")

        _add("interactive",    InteractiveVizTab(),
             "Interactive Plots", "Plotly charts — open in browser")

        _add("insights",       InsightsTab(),
             "Insights",       "Deep engineering analysis · Pass/Warning/Fail · Recommendations")

        _add("ml",             MLTab(),
             "ML Analysis",    "S11 Random Forest · Gain SVR · S21 RF · 3D RF")

        _add("reports",        ReportsTab(),
             "Reports",        "Export PDF report · CSV · Excel workbook")

        sb2 = QStatusBar()
        sb2.setObjectName("status_bar")
        self.setStatusBar(sb2)
        sb2.showMessage("RF Intelligence Platform ready  ·  Load CSV files to begin")

    def _navigate(self, key):
        if key not in self._pages:
            return
        if self._active_key and self._active_key in self._nav_buttons:
            self._nav_buttons[self._active_key].setObjectName("nav_btn")
            self._nav_buttons[self._active_key].setStyle(
                self._nav_buttons[self._active_key].style())

        self._active_key = key
        btn = self._nav_buttons[key]
        btn.setObjectName("nav_btn_active")
        btn.setStyle(btn.style())

        page, title, subtitle = self._pages[key]
        self._page_title.setText(title)
        self._page_subtitle.setText(subtitle)
        
        # Animate tab transition
        self._opacity_effect.setOpacity(0.0)
        self._stack.setCurrentWidget(page)
        self._anim = QPropertyAnimation(self._opacity_effect, b"opacity")
        self._anim.setDuration(250)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutQuad)
        self._anim.start()

        self.statusBar().showMessage(f"  {title}  ·  {subtitle}")

    def _toggle_theme(self):
        if self._theme == "dark":
            self._theme = "light"
            self.setStyleSheet(LIGHT_STYLESHEET)
            self._theme_btn.setText("  ●  Black Mode")
            self.statusBar().showMessage("  White theme enabled")
        else:
            self._theme = "dark"
            self.setStyleSheet(DARK_STYLESHEET)
            self._theme_btn.setText("  ◐  White Mode")
            self.statusBar().showMessage("  Black theme enabled")

    def _on_files_updated(self, records):
        """
        Called every time files are loaded or parameters extracted.
        Sends file records to ALL tabs that need them.
        """
        tabs_to_update = [
            "preprocessing", "visualization", "interactive",
            "insights", "ml", "reports"
        ]
        for key in tabs_to_update:
            page = self._pages[key][0]
            if hasattr(page, "set_files"):
                page.set_files(records)

        n = len(records)
        ok = sum(1 for r in records if not r.get("error"))
        self.statusBar().showMessage(
            f"  {ok}/{n} file(s) loaded successfully  ·  "
            "Go to ML Analysis to run models")
