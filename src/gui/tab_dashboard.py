"""
RF Intelligence Platform — Dashboard Tab
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QGridLayout, QScrollArea, QFrame, QSizePolicy
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
import sqlite3, os


DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..", "data", "database", "rf_data.db")


def _card(title, value, unit="", sub="", color="#58A6FF"):
    frame = QFrame()
    frame.setObjectName("card")
    frame.setMinimumHeight(110)
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 14)
    lay.setSpacing(2)

    t = QLabel(title.upper())
    t.setObjectName("card_title")
    lay.addWidget(t)

    row = QHBoxLayout()
    row.setSpacing(6)
    v = QLabel(str(value))
    v.setObjectName("metric_value")
    v.setStyleSheet(f"color: {color}; font-size: 30px; font-weight: 700;"
                    "font-family: 'Consolas', monospace;")
    row.addWidget(v)
    if unit:
        u = QLabel(unit)
        u.setObjectName("metric_unit")
        u.setAlignment(Qt.AlignmentFlag.AlignBottom)
        row.addWidget(u)
    row.addStretch()
    lay.addLayout(row)

    if sub:
        s = QLabel(sub)
        s.setObjectName("metric_sub")
        lay.addWidget(s)

    lay.addStretch()
    return frame, v


class DashboardTab(QWidget):
    def __init__(self):
        super().__init__()
        self._build_ui()

        # refresh every 3s
        self._timer = QTimer()
        self._timer.timeout.connect(self.refresh)
        self._timer.start(3000)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(24)

        # ── Section: KPI cards ────────────────────────────────
        grid = QGridLayout()
        grid.setSpacing(16)

        self._card_files, self._val_files = _card("Files Loaded", "—", "", "total datasets")
        self._card_params, self._val_params = _card("Parameters Extracted", "—", "", "across all files", "#3FB950")
        self._card_anom,  self._val_anom  = _card("Anomalies Detected", "—", "%", "by Isolation Forest", "#F85149")
        self._card_hist,  self._val_hist  = _card("Actions Logged", "—", "", "processing history", "#D29922")

        grid.addWidget(self._card_files,  0, 0)
        grid.addWidget(self._card_params, 0, 1)
        grid.addWidget(self._card_anom,   0, 2)
        grid.addWidget(self._card_hist,   0, 3)
        root.addLayout(grid)

        # ── Section: Data type breakdown ──────────────────────
        row2 = QHBoxLayout()
        row2.setSpacing(16)

        # Type distribution card
        type_frame = QFrame()
        type_frame.setObjectName("card")
        type_lay = QVBoxLayout(type_frame)
        type_lay.setContentsMargins(16, 14, 16, 14)
        t = QLabel("DATA TYPES LOADED")
        t.setObjectName("card_title")
        type_lay.addWidget(t)
        self._type_labels = {}
        for dt in ["S11", "Gain", "S21", "3D_AllFreq", "3D_SingleFreq", "Unknown"]:
            row = QHBoxLayout()
            dot = QLabel("●")
            dot.setFixedWidth(16)
            colors = {"S11":"#58A6FF","Gain":"#3FB950","S21":"#D29922",
                      "3D_AllFreq":"#BC8CFF","3D_SingleFreq":"#79C0FF","Unknown":"#484F58"}
            dot.setStyleSheet(f"color:{colors.get(dt,'#888')};font-size:16px;")
            lbl = QLabel(dt)
            lbl.setObjectName("muted")
            cnt = QLabel("0")
            cnt.setStyleSheet("color:#C9D1D9;font-weight:600;")
            cnt.setAlignment(Qt.AlignmentFlag.AlignRight)
            row.addWidget(dot); row.addWidget(lbl); row.addStretch(); row.addWidget(cnt)
            type_lay.addLayout(row)
            self._type_labels[dt] = cnt
        type_lay.addStretch()
        row2.addWidget(type_frame, 1)

        # Recent history card
        hist_frame = QFrame()
        hist_frame.setObjectName("card")
        hist_lay = QVBoxLayout(hist_frame)
        hist_lay.setContentsMargins(16, 14, 16, 14)
        ht = QLabel("RECENT ACTIVITY")
        ht.setObjectName("card_title")
        hist_lay.addWidget(ht)
        self._history_widget = QLabel("No activity yet.")
        self._history_widget.setObjectName("log_box")
        self._history_widget.setWordWrap(True)
        self._history_widget.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._history_widget.setMinimumHeight(160)
        hist_lay.addWidget(self._history_widget)
        row2.addWidget(hist_frame, 2)

        root.addLayout(row2)

        # ── Section: System status bar ────────────────────────
        status_frame = QFrame()
        status_frame.setObjectName("card")
        status_frame.setMaximumHeight(60)
        sl = QHBoxLayout(status_frame)
        sl.setContentsMargins(16, 10, 16, 10)

        for label, color in [
            ("● DB Connected", "#3FB950"),
            ("● Engine Ready", "#3FB950"),
            ("● ML Modules Loaded", "#3FB950"),
        ]:
            lbl = QLabel(label)
            lbl.setStyleSheet(f"color:{color};font-size:12px;font-weight:600;")
            sl.addWidget(lbl)
            sl.addSpacing(24)
        sl.addStretch()
        root.addWidget(status_frame)
        root.addStretch()

        self.refresh()

    def refresh(self):
        try:
            if not os.path.exists(DB_PATH):
                return
            conn = sqlite3.connect(DB_PATH)

            # file count
            n_files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            self._val_files.setText(str(n_files))

            # param count
            n_params = conn.execute("SELECT COUNT(*) FROM parameters").fetchone()[0]
            self._val_params.setText(str(n_params))

            # anomaly
            anom_row = conn.execute(
                "SELECT metric_value FROM ml_results WHERE model_name='Isolation Forest' "
                "AND metric_name='anomaly_pct' ORDER BY run_at DESC LIMIT 1"
            ).fetchone()
            self._val_anom.setText(str(anom_row[0]) if anom_row else "—")

            # history count
            n_hist = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
            self._val_hist.setText(str(n_hist))

            # type breakdown
            rows = conn.execute(
                "SELECT data_type, COUNT(*) FROM files GROUP BY data_type"
            ).fetchall()
            counts = dict(rows)
            for dt, lbl in self._type_labels.items():
                lbl.setText(str(counts.get(dt, 0)))

            # recent history
            hist = conn.execute(
                "SELECT timestamp, action FROM history ORDER BY timestamp DESC LIMIT 8"
            ).fetchall()
            if hist:
                lines = []
                for ts, action in hist:
                    short_ts = ts[11:19] if len(ts) > 19 else ts
                    lines.append(f"[{short_ts}]  {action}")
                self._history_widget.setText("\n".join(lines))

            conn.close()
        except Exception as e:
            import traceback
            traceback.print_exc()
