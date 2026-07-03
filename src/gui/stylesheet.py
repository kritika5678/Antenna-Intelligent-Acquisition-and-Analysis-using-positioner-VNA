"""
RF Intelligence Platform — Master Stylesheet
Top-notch modern theme inspired by premium analytics dashboards.
Features glassmorphic hints, polished typography, and refined color palettes.
"""

STYLESHEET = """
/* ─── Global ─────────────────────────────────────────────── */
QWidget {
    background-color: #0A0E14;
    color: #E2E8F0;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    font-size: 13px;
}

QLabel {
    background-color: transparent;
}

QMainWindow {
    background-color: #0A0E14;
}

/* ─── Sidebar ─────────────────────────────────────────────── */
#sidebar {
    background-color: #111823;
    border-right: 1px solid #1E293B;
    min-width: 230px;
    max-width: 230px;
}

#logo_label {
    color: #38BDF8;
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 1.5px;
    padding: 30px 24px 10px 24px;
}

#version_label {
    color: #64748B;
    font-size: 11px;
    padding: 0px 24px 24px 24px;
    letter-spacing: 0.5px;
}

#divider {
    background-color: #1E293B;
    max-height: 1px;
    margin: 8px 20px;
}

/* ─── Nav Buttons ─────────────────────────────────────────── */
#nav_btn {
    background-color: transparent;
    color: #94A3B8;
    border: none;
    border-radius: 8px;
    padding: 12px 20px;
    text-align: left;
    font-size: 13px;
    font-weight: 500;
    margin: 4px 16px;
    transition: all 0.2s ease;
}

#nav_btn:hover {
    background-color: rgba(56, 189, 248, 0.1);
    color: #E2E8F0;
}

#nav_btn_active {
    background-color: rgba(56, 189, 248, 0.15);
    color: #38BDF8;
    border: none;
    border-left: 4px solid #38BDF8;
    border-radius: 8px;
    padding: 12px 16px;
    text-align: left;
    font-size: 13px;
    font-weight: 600;
    margin: 4px 16px;
}

/* ─── Content Area ────────────────────────────────────────── */
#content_area {
    background-color: #0A0E14;
}

#page_title {
    color: #F8FAFC;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: 0.4px;
    padding: 36px 40px 6px 40px;
}

#page_subtitle {
    color: #64748B;
    font-size: 14px;
    padding: 0px 40px 28px 40px;
}

/* ─── Cards ───────────────────────────────────────────────── */
#card {
    background-color: #111823;
    border: 1px solid #1E293B;
    border-radius: 12px;
}

#card:hover {
    border: 1px solid #334155;
    background-color: #141C29;
}

#card_title {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

#metric_value {
    color: #F8FAFC;
    font-size: 32px;
    font-weight: 800;
    font-family: 'Consolas', 'Courier New', monospace;
}

#metric_unit {
    color: #38BDF8;
    font-size: 14px;
    font-weight: 600;
}

#metric_sub {
    color: #64748B;
    font-size: 12px;
    margin-top: 4px;
}

/* ─── Buttons ─────────────────────────────────────────────── */
#btn_primary {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #38BDF8);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-size: 13px;
    font-weight: 600;
    min-height: 38px;
}

#btn_primary:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0369A1, stop:1 #0EA5E9);
}

#btn_primary:pressed {
    background-color: #0369A1;
}

#btn_secondary {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 10px 24px;
    font-size: 13px;
    font-weight: 500;
    min-height: 38px;
}

#btn_secondary:hover {
    background-color: #334155;
    border-color: #94A3B8;
}

#btn_success {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #059669, stop:1 #10B981);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-size: 13px;
    font-weight: 600;
    min-height: 38px;
}

#btn_success:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #047857, stop:1 #059669);
}

#btn_danger {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #E11D48, stop:1 #FB7185);
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-size: 13px;
    font-weight: 600;
    min-height: 38px;
}

/* ─── Tables ──────────────────────────────────────────────── */
QTableWidget {
    background-color: #111823;
    border: 1px solid #1E293B;
    border-radius: 10px;
    gridline-color: #1E293B;
    selection-background-color: rgba(56, 189, 248, 0.2);
    selection-color: #38BDF8;
    alternate-background-color: #0A0E14;
}

QTableWidget::item {
    padding: 10px 14px;
    border-bottom: 1px solid #1E293B;
}

QHeaderView::section {
    background-color: #0A0E14;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 12px 14px;
    border: none;
    border-bottom: 1px solid #1E293B;
}

/* ─── Progress Bar ────────────────────────────────────────── */
QProgressBar {
    background-color: #1E293B;
    border: none;
    border-radius: 5px;
    height: 8px;
    text-align: center;
    color: transparent;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38BDF8, stop:1 #818CF8);
    border-radius: 5px;
}

/* ─── ComboBox ────────────────────────────────────────────── */
QComboBox {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 14px;
    color: #E2E8F0;
    min-height: 36px;
}

QComboBox:hover { border-color: #38BDF8; }

QComboBox::drop-down {
    border: none;
    width: 32px;
}

QComboBox QAbstractItemView {
    background-color: #111823;
    border: 1px solid #334155;
    border-radius: 8px;
    selection-background-color: rgba(56, 189, 248, 0.2);
    padding: 6px;
}

/* ─── Scroll Area ─────────────────────────────────────────── */
QScrollArea {
    border: none;
    background-color: transparent;
}

QScrollBar:vertical {
    background-color: #0A0E14;
    width: 10px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background-color: #334155;
    border-radius: 5px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover { background-color: #475569; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }

QScrollBar:horizontal {
    background-color: #0A0E14;
    height: 10px;
    border-radius: 5px;
}

QScrollBar::handle:horizontal {
    background-color: #334155;
    border-radius: 5px;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }

/* ─── Tab Widget ──────────────────────────────────────────── */
QTabWidget::pane {
    border: 1px solid #1E293B;
    border-radius: 10px;
    background-color: #111823;
}

QTabBar::tab {
    background-color: transparent;
    color: #94A3B8;
    padding: 10px 22px;
    border-bottom: 2px solid transparent;
    font-size: 14px;
    font-weight: 500;
}

QTabBar::tab:selected {
    color: #38BDF8;
    border-bottom: 2px solid #38BDF8;
}

QTabBar::tab:hover { color: #E2E8F0; }

/* ─── Text / Input ────────────────────────────────────────── */
QLineEdit, QTextEdit, QPlainTextEdit {
    background-color: #111823;
    border: 1px solid #334155;
    border-radius: 8px;
    color: #E2E8F0;
    padding: 10px 14px;
    selection-background-color: rgba(56, 189, 248, 0.2);
}

QLineEdit:focus, QTextEdit:focus {
    border-color: #38BDF8;
    outline: none;
}

/* ─── Status Bar ──────────────────────────────────────────── */
QStatusBar {
    background-color: #111823;
    border-top: 1px solid #1E293B;
    color: #94A3B8;
    font-size: 12px;
    padding: 6px 14px;
}

/* ─── Tooltips ────────────────────────────────────────────── */
QToolTip {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 12px;
}

/* ─── Splitter ────────────────────────────────────────────── */
QSplitter::handle {
    background-color: #1E293B;
    width: 2px;
    height: 2px;
}

/* ─── Group Box ───────────────────────────────────────────── */
QGroupBox {
    border: 1px solid #1E293B;
    border-radius: 10px;
    margin-top: 16px;
    padding-top: 12px;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 10px;
    left: 14px;
}

/* ─── CheckBox ────────────────────────────────────────────── */
QCheckBox {
    color: #E2E8F0;
    spacing: 10px;
}

QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border: 1px solid #334155;
    border-radius: 4px;
    background-color: #1E293B;
}

QCheckBox::indicator:checked {
    background-color: #38BDF8;
    border-color: #38BDF8;
    image: url(''); /* In qt normally requires image but colored bg works well */
}

/* ─── Spin Box ────────────────────────────────────────────── */
QSpinBox, QDoubleSpinBox {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 8px;
    color: #E2E8F0;
    padding: 8px 12px;
}

/* ─── Label variants ──────────────────────────────────────── */
#tag_green {
    background-color: rgba(16, 185, 129, 0.2);
    color: #10B981;
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
}

#tag_yellow {
    background-color: rgba(245, 158, 11, 0.2);
    color: #F59E0B;
    border: 1px solid rgba(245, 158, 11, 0.3);
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
}

#tag_red {
    background-color: rgba(244, 63, 94, 0.2);
    color: #F43F5E;
    border: 1px solid rgba(244, 63, 94, 0.3);
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
}

#tag_blue {
    background-color: rgba(56, 189, 248, 0.2);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
}

#insight_box {
    background-color: rgba(56, 189, 248, 0.05);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-left: 4px solid #38BDF8;
    border-radius: 8px;
    padding: 16px 20px;
    color: #E2E8F0;
    font-size: 14px;
    line-height: 1.6;
}

#log_box {
    background-color: #0A0E14;
    border: 1px solid #1E293B;
    border-radius: 8px;
    color: #10B981;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
    padding: 16px;
}

/* ─── Typography & Utilities ──────────────────────────────── */
#h1 { font-size: 30px; font-weight: 800; color: #F8FAFC; }
#h2 { font-size: 22px; font-weight: 700; color: #E2E8F0; }
#h3 { font-size: 16px; font-weight: 700; color: #E2E8F0; }
#h4 { font-size: 14px; font-weight: 600; color: #E2E8F0; }
#muted { font-size: 13px; color: #94A3B8; }
#muted_small { font-size: 11px; color: #64748B; }
#success_text { font-size: 13px; font-weight: 600; color: #10B981; }
#warning_text { font-size: 13px; font-weight: 600; color: #F59E0B; }
#error_text { font-size: 13px; font-weight: 600; color: #F43F5E; }
#info_text { font-size: 13px; font-weight: 600; color: #38BDF8; }
#icon_large { font-size: 24px; color: #E2E8F0; }
#icon_medium { font-size: 18px; color: #94A3B8; }
#divider_line { background-color: #1E293B; min-height: 1px; max-height: 1px; }
"""

DARK_STYLESHEET = STYLESHEET


def _build_light_stylesheet():
    replacements = {
        "#0A0E14": "#F8FAFC",
        "#111823": "#FFFFFF",
        "#1E293B": "#E2E8F0",
        "#334155": "#CBD5E1",
        "#64748B": "#475569",
        "#94A3B8": "#64748B",
        "#E2E8F0": "#0F172A",
        "#F8FAFC": "#020617",
        "#38BDF8": "#0284C7",
        "#0284C7": "#0284C7",
        "rgba(56, 189, 248, 0.1)": "rgba(2, 132, 199, 0.1)",
        "rgba(56, 189, 248, 0.15)": "rgba(2, 132, 199, 0.15)",
        "rgba(56, 189, 248, 0.2)": "rgba(2, 132, 199, 0.2)",
        "rgba(56, 189, 248, 0.05)": "rgba(2, 132, 199, 0.05)",
        "rgba(56, 189, 248, 0.3)": "rgba(2, 132, 199, 0.3)",
        "#141C29": "#F1F5F9",
        "#FFFFFF": "#FFFFFF",
    }
    s = STYLESHEET
    for k, v in replacements.items():
        s = s.replace(k, f"__TMP_{hash(k)}__")
    for k, v in replacements.items():
        s = s.replace(f"__TMP_{hash(k)}__", v)
    css = s + """

QWidget {
    font-weight: 500;
}

#btn_primary {
    color: #FFFFFF;
}

#btn_success {
    color: #FFFFFF;
}

#btn_danger {
    color: #FFFFFF;
}

#nav_btn_active {
    color: #0284C7;
    border-left: 4px solid #0284C7;
}

QTabBar::tab:selected {
    color: #0284C7;
    border-bottom: 2px solid #0284C7;
}
"""
    return css

LIGHT_STYLESHEET = _build_light_stylesheet()
