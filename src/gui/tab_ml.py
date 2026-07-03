"""
RF Intelligence Platform — ML Analysis Tab (Fixed)
"""

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QTabWidget, QComboBox, QDoubleSpinBox,
    QSizePolicy, QScrollArea, QSplitter
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar

from core.ml_engine import (
    query_3d_manual,
    query_gain_manual,
    query_s11_manual,
    run_s11_ml,
    run_gain_ml,
    run_s21_ml,
    run_3d_ml,
)
from core.engine import log_history, save_ml_result


# ── Background worker thread ──────────────────────────────────
class MLWorker(QThread):
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, fn, kwargs):
        super().__init__()
        self.fn     = fn
        self.kwargs = kwargs

    def run(self):
        try:
            self.finished.emit(self.fn(**self.kwargs))
        except Exception as e:
            self.error.emit(str(e))


# ── Metric card helper ────────────────────────────────────────
def _metric_card(title, color="#58A6FF"):
    """Returns (frame, value_label). Title wraps, value is large."""
    f = QFrame()
    f.setObjectName("card")
    f.setMinimumWidth(140)
    f.setMinimumHeight(126)
    f.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 12, 14, 12)
    lay.setSpacing(6)

    t = QLabel(title)
    t.setObjectName("muted_small")
    t.setWordWrap(True)
    t.setAlignment(Qt.AlignmentFlag.AlignLeft)

    v = QLabel("—")
    v.setObjectName("metric_value")
    v.setAlignment(Qt.AlignmentFlag.AlignLeft)

    lay.addWidget(t)
    lay.addWidget(v)
    lay.addStretch()
    return f, v


class MLTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []
        self._workers = []   # keep references so GC doesn't kill them
        self._build_ui()

    def set_files(self, records):
        self.file_records = records
        self._refresh_all_combos()

    # ─────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 8, 24, 24)
        root.setSpacing(10)

        info = QLabel(
            "Select the correct file for each tab, then click Run. "
            "Models run in background — GUI stays responsive.")
        info.setObjectName("muted")
        root.addWidget(info)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_s11_tab(),  "📡  S11 — Random Forest")
        self._tabs.addTab(self._build_gain_tab(), "📶  Gain — SVR")
        self._tabs.addTab(self._build_s21_tab(),  "🔗  S21 — Random Forest")
        self._tabs.addTab(self._build_3d_tab(),   "🌐  3D — Random Forest")
        root.addWidget(self._tabs, 1)

    # ── Shared layout builder ─────────────────────────────────
    def _make_tab_layout(self, ctrl_widget):
        """
        Returns (outer_widget, metrics_row_layout, canvas_container).
        ctrl_widget is the top control bar already built.
        """
        w   = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        lay.addWidget(ctrl_widget)

        # Metrics row — scrollable so cards never get cut off
        scroll = QScrollArea()
        scroll.setObjectName("scroll_area")
        scroll.setWidgetResizable(True)
        
        metrics_widget = QWidget()
        metrics_widget.setObjectName("transparent_widget")
        metrics_row = QHBoxLayout(metrics_widget)
        metrics_row.setContentsMargins(0, 0, 0, 0)
        metrics_row.setSpacing(10)
        scroll.setWidget(metrics_widget)
        lay.addWidget(scroll)

        # Canvas container — takes remaining space
        canvas_container = QFrame()
        canvas_container.setObjectName("card")
        canvas_container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        cc_lay = QVBoxLayout(canvas_container)
        cc_lay.setContentsMargins(0, 0, 0, 0)
        placeholder = QLabel("Plot will appear here after running the model.")
        placeholder.setObjectName("muted")
        cc_lay.addWidget(placeholder)
        lay.addWidget(canvas_container, 1)

        return w, metrics_row, canvas_container

    def _make_ctrl_bar(self, label_text, combo, btn, status_lbl, extra_widgets=None):
        """Build a two-row control panel with room for custom query inputs."""
        ctrl = QFrame()
        ctrl.setObjectName("card")
        ctrl.setMinimumHeight(118 if extra_widgets else 78)
        ctrl.setMaximumHeight(16777215)

        outer = QVBoxLayout(ctrl)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(10)

        lbl = QLabel(label_text)
        lbl.setObjectName("muted")
        lbl.setFixedWidth(86)
        top.addWidget(lbl)
        top.addWidget(combo, 1)
        top.addWidget(btn)
        outer.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(10)
        if extra_widgets:
            custom_lbl = QLabel("Custom Entry:")
            custom_lbl.setObjectName("info_text")
            custom_lbl.setFixedWidth(86)
            bottom.addWidget(custom_lbl)
            for w in extra_widgets:
                bottom.addWidget(w)
            bottom.addStretch(1)
        else:
            bottom.addStretch(1)

        status_lbl.setWordWrap(True)
        status_lbl.setMinimumHeight(26)
        status_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bottom.addWidget(status_lbl, 2)
        outer.addLayout(bottom)
        return ctrl

    # ─────────────────────────────────────────────────────────
    # TAB 1 — S11
    # ─────────────────────────────────────────────────────────
    def _build_s11_tab(self):
        self._s11_combo  = QComboBox()
        self._s11_combo.setMinimumWidth(280)
        self._s11_combo.setObjectName("combo")

        btn = QPushButton("▶  Train / Predict")
        btn.setObjectName("btn_primary")
        btn.setFixedHeight(36)
        btn.clicked.connect(self._run_s11)

        freq_lbl = QLabel("New Freq (GHz):")
        freq_lbl.setObjectName("muted")
        self._s11_query_freq = QDoubleSpinBox()
        self._s11_query_freq.setRange(0.001, 100.0)
        self._s11_query_freq.setValue(2.4)
        self._s11_query_freq.setSingleStep(0.1)
        self._s11_query_freq.setDecimals(4)
        self._s11_query_freq.setFixedWidth(92)

        query_btn = QPushButton("🔎  Query + VSWR")
        query_btn.setObjectName("btn_secondary")
        query_btn.setFixedHeight(36)
        query_btn.clicked.connect(self._query_s11)

        self._s11_status = QLabel("Load files first.")
        self._s11_status.setObjectName("muted_small")

        ctrl = self._make_ctrl_bar(
            "S11 File:", self._s11_combo, btn, self._s11_status,
            extra_widgets=[freq_lbl, self._s11_query_freq, query_btn])
        w, mc, self._s11_canvas_container = self._make_tab_layout(ctrl)

        self._s11_cards = {}
        for title, color in [
            ("R² Score",         "#3FB950"),
            ("Resonance (GHz)",  "#58A6FF"),
            ("Min S11 (dB)",     "#F85149"),
            ("Min VSWR",         "#D29922"),
            ("Bandwidth (MHz)",  "#BC8CFF"),
            ("Query S11 (dB)",   "#58A6FF"),
            ("Query VSWR",       "#D29922"),
            ("Filtered Points",  "#8B949E"),
        ]:
            card, val = _metric_card(title, color)
            mc.addWidget(card)
            self._s11_cards[title] = val
        mc.addStretch()
        return w

    def _run_s11(self):
        rec = self._get_record(self._s11_combo, "S11")
        if rec is None:
            self._s11_status.setText("⚠  Select an S11 file first.")
            return
        df = rec.get("data_preprocessed", rec.get("data"))
        if df is None:
            self._s11_status.setText("⚠  No data loaded.")
            return
        self._s11_status.setText("⏳  Training Random Forest…")
        w = MLWorker(run_s11_ml, {"df": df})
        w.finished.connect(self._on_s11_done)
        w.error.connect(lambda e: self._s11_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _query_s11(self):
        rec = self._get_record(self._s11_combo, "S11")
        if rec is None:
            self._s11_status.setText("⚠  Select an S11 file first.")
            return
        df = rec.get("data_preprocessed", rec.get("data"))
        if df is None:
            self._s11_status.setText("⚠  No data loaded.")
            return
        self._s11_status.setText("⏳  Querying new S11 frequency…")
        w = MLWorker(query_s11_manual, {
            "df": df,
            "target_freq": self._s11_query_freq.value(),
        })
        w.finished.connect(self._on_s11_query_done)
        w.error.connect(lambda e: self._s11_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _on_s11_done(self, res):
        if res.get("error"):
            self._s11_status.setText(f"❌ {res['error']}")
            return
        self._s11_cards["R² Score"].setText(str(res["r2"]))
        self._s11_cards["Resonance (GHz)"].setText(str(res["res_freq"]))
        self._s11_cards["Min S11 (dB)"].setText(str(res["min_s11"]))
        self._s11_cards["Min VSWR"].setText(str(res["min_vswr"]))
        self._s11_cards["Bandwidth (MHz)"].setText(str(res["bw_mhz"]))
        self._s11_cards["Filtered Points"].setText(str(res["n_filtered"]))
        self._embed_fig(res["fig"], self._s11_canvas_container)
        self._s11_status.setText(
            f"✓  R²={res['r2']}  |  Resonance={res['res_freq']} GHz"
            f"  |  BW={res['bw_mhz']} MHz")
        save_ml_result("S11 RF", "R2",        res["r2"])
        save_ml_result("S11 RF", "Resonance", res["res_freq"])
        save_ml_result("S11 RF", "BW_MHz",    res["bw_mhz"])
        log_history("ML: S11", f"R²={res['r2']} Res={res['res_freq']}GHz")

    def _on_s11_query_done(self, res):
        if res.get("error"):
            self._s11_status.setText(f"❌ {res['error']}")
            return
        self._s11_cards["R² Score"].setText(str(res["r2"]))
        self._s11_cards["Query S11 (dB)"].setText(str(res["predicted_s11"]))
        self._s11_cards["Query VSWR"].setText(str(res["predicted_vswr"]))
        self._embed_fig(res["fig"], self._s11_canvas_container)
        note = " extrapolated" if res["is_extrapolated"] else ""
        self._s11_status.setText(
            f"✓  {res['target_freq']} GHz → S11={res['predicted_s11']} dB"
            f"  |  VSWR={res['predicted_vswr']}{note}")
        save_ml_result("S11 Manual Query", "S11_dB", res["predicted_s11"],
                       f"Freq={res['target_freq']}GHz")
        save_ml_result("S11 Manual Query", "VSWR", res["predicted_vswr"],
                       f"Freq={res['target_freq']}GHz")
        log_history("ML: S11 Query",
                    f"{res['target_freq']}GHz -> {res['predicted_s11']}dB")

    # ─────────────────────────────────────────────────────────
    # TAB 2 — GAIN
    # ─────────────────────────────────────────────────────────
    def _build_gain_tab(self):
        self._gain_combo = QComboBox()
        self._gain_combo.setMinimumWidth(280)
        self._gain_combo.setObjectName("combo")

        btn = QPushButton("▶  Train + Radiation")
        btn.setObjectName("btn_primary")
        btn.setFixedHeight(36)
        btn.clicked.connect(self._run_gain)

        angle_lbl = QLabel("New Angle (°):")
        angle_lbl.setObjectName("muted")
        self._gain_query_angle = QDoubleSpinBox()
        self._gain_query_angle.setRange(-360, 720)
        self._gain_query_angle.setValue(90.0)
        self._gain_query_angle.setSingleStep(5.0)
        self._gain_query_angle.setDecimals(2)
        self._gain_query_angle.setFixedWidth(82)

        query_btn = QPushButton("🔎  Query + Radiation")
        query_btn.setObjectName("btn_secondary")
        query_btn.setFixedHeight(36)
        query_btn.clicked.connect(self._query_gain)

        self._gain_status = QLabel("Load files first.")
        self._gain_status.setObjectName("muted")

        ctrl = self._make_ctrl_bar(
            "Gain File:", self._gain_combo, btn, self._gain_status,
            extra_widgets=[angle_lbl, self._gain_query_angle, query_btn])
        w, mc, self._gain_canvas_container = self._make_tab_layout(ctrl)

        self._gain_cards = {}
        for title, color in [
            ("R² Score",       "#3FB950"),
            ("Peak Gain (dBi)","#58A6FF"),
            ("Peak Angle (°)", "#D29922"),
            ("Query Gain (dBi)","#3FB950"),
            ("Query Angle (°)", "#D29922"),
            ("Avg Gain (dBi)", "#BC8CFF"),
            ("Gain Range (dB)","#F85149"),
        ]:
            card, val = _metric_card(title, color)
            mc.addWidget(card)
            self._gain_cards[title] = val
        mc.addStretch()
        return w

    def _run_gain(self):
        rec = self._get_record(self._gain_combo, "Gain")
        if rec is None:
            self._gain_status.setText("⚠  Select a Gain file first.")
            return
        df = rec.get("data_preprocessed", rec.get("data"))
        if df is None:
            self._gain_status.setText("⚠  No data.")
            return
        self._gain_status.setText("⏳  Training SVR (may take ~10 s)…")
        w = MLWorker(run_gain_ml, {"df": df})
        w.finished.connect(self._on_gain_done)
        w.error.connect(lambda e: self._gain_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _query_gain(self):
        rec = self._get_record(self._gain_combo, "Gain")
        if rec is None:
            self._gain_status.setText("⚠  Select a Gain file first.")
            return
        df = rec.get("data_preprocessed", rec.get("data"))
        if df is None:
            self._gain_status.setText("⚠  No data.")
            return
        self._gain_status.setText("⏳  Querying new gain angle…")
        w = MLWorker(query_gain_manual, {
            "df": df,
            "target_angle": self._gain_query_angle.value(),
        })
        w.finished.connect(self._on_gain_query_done)
        w.error.connect(lambda e: self._gain_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _on_gain_done(self, res):
        if res.get("error"):
            self._gain_status.setText(f"❌ {res['error']}")
            return
        self._gain_cards["R² Score"].setText(str(res["r2"]))
        self._gain_cards["Peak Gain (dBi)"].setText(str(res["peak_gain"]))
        self._gain_cards["Peak Angle (°)"].setText(str(res["peak_angle"]))
        self._gain_cards["Avg Gain (dBi)"].setText(str(res["avg_gain"]))
        self._gain_cards["Gain Range (dB)"].setText(str(res["gain_range"]))
        self._embed_fig(res["fig"], self._gain_canvas_container)
        self._gain_status.setText(
            f"✓  R²={res['r2']}  |  Peak={res['peak_gain']} dBi"
            f"  @  {res['peak_angle']}°")
        save_ml_result("Gain SVR", "R2",        res["r2"])
        save_ml_result("Gain SVR", "Peak_Gain", res["peak_gain"])
        log_history("ML: Gain SVR", f"R²={res['r2']} Peak={res['peak_gain']}dBi")

    def _on_gain_query_done(self, res):
        if res.get("error"):
            self._gain_status.setText(f"❌ {res['error']}")
            return
        self._gain_cards["R² Score"].setText(str(res["r2"]))
        self._gain_cards["Peak Gain (dBi)"].setText(str(res["peak_gain"]))
        self._gain_cards["Peak Angle (°)"].setText(str(res["peak_angle"]))
        self._gain_cards["Query Gain (dBi)"].setText(str(res["predicted_gain"]))
        self._gain_cards["Query Angle (°)"].setText(str(res["target_angle"]))
        self._gain_cards["Avg Gain (dBi)"].setText(str(res["avg_gain"]))
        self._gain_cards["Gain Range (dB)"].setText(str(res["gain_range"]))
        self._embed_fig(res["fig"], self._gain_canvas_container)
        note = " extrapolated" if res["is_extrapolated"] else ""
        self._gain_status.setText(
            f"✓  {res['target_angle']}° → Gain={res['predicted_gain']} dBi"
            f"  |  Polar pattern updated{note}")
        save_ml_result("Gain Manual Query", "Gain_dBi", res["predicted_gain"],
                       f"Angle={res['target_angle']}deg")
        log_history("ML: Gain Query",
                    f"{res['target_angle']}deg -> {res['predicted_gain']}dBi")

    # ─────────────────────────────────────────────────────────
    # TAB 3 — S21
    # ─────────────────────────────────────────────────────────
    def _build_s21_tab(self):
        self._s21_combo = QComboBox()
        self._s21_combo.setMinimumWidth(220)
        self._s21_combo.setObjectName("combo")

        angle_lbl = QLabel("Angle (°):")
        angle_lbl.setObjectName("muted")
        self._s21_angle = QDoubleSpinBox()
        self._s21_angle.setRange(-180, 360)
        self._s21_angle.setValue(0.0)
        self._s21_angle.setSingleStep(5.0)
        self._s21_angle.setFixedWidth(75)

        freq_lbl = QLabel("Freq (GHz):")
        freq_lbl.setObjectName("muted")
        self._s21_freq = QDoubleSpinBox()
        self._s21_freq.setRange(0.1, 100.0)
        self._s21_freq.setValue(1.0)
        self._s21_freq.setSingleStep(0.5)
        self._s21_freq.setDecimals(3)
        self._s21_freq.setFixedWidth(85)

        btn = QPushButton("▶  Run S21 + Radiation")
        btn.setObjectName("btn_primary")
        btn.setFixedHeight(36)
        btn.clicked.connect(self._run_s21)

        self._s21_status = QLabel("Load files first.")
        self._s21_status.setObjectName("muted")

        ctrl = self._make_ctrl_bar(
            "3D File:", self._s21_combo, btn, self._s21_status,
            extra_widgets=[angle_lbl, self._s21_angle, freq_lbl, self._s21_freq])
        w, mc, self._s21_canvas_container = self._make_tab_layout(ctrl)

        self._s21_cards = {}
        for title, color in [
            ("R² Score",          "#3FB950"),
            ("Peak S21 (dB)",     "#58A6FF"),
            ("Target S21 (dB)",   "#3FB950"),
            ("Target Angle (°)",  "#D29922"),
            ("Target Freq (GHz)", "#BC8CFF"),
        ]:
            card, val = _metric_card(title, color)
            mc.addWidget(card)
            self._s21_cards[title] = val
        mc.addStretch()
        return w

    def _run_s21(self):
        rec = self._get_record(self._s21_combo, "3D_AllFreq")
        if rec is None:
            self._s21_status.setText("⚠  Select a 3D AllFreq file.")
            return
        if "cube" not in rec:
            self._s21_status.setText("⚠  File not loaded as 3D AllFreq.")
            return
        cube    = rec["cube"]
        freqs   = rec["freqs"] / 1e9
        phi_azs = rec["phi_azs"]
        elevs   = rec["elevs"]
        elev0   = np.argmin(np.abs(elevs))
        # shape → (n_phi_az, n_freqs)  matches notebook's s21_matrix[freq, angle]
        s21_matrix = cube[:, elev0, :].T

        self._s21_status.setText("⏳  Training S21 Random Forest…")
        w = MLWorker(run_s21_ml, {
            "freqs_ghz":    freqs,
            "angles_deg":   phi_azs,
            "s21_matrix":   s21_matrix,
            "target_angle": self._s21_angle.value(),
            "target_freq":  self._s21_freq.value(),
        })
        w.finished.connect(self._on_s21_done)
        w.error.connect(lambda e: self._s21_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _on_s21_done(self, res):
        if res.get("error"):
            self._s21_status.setText(f"❌ {res['error']}")
            return
        self._s21_cards["R² Score"].setText(str(res["r2"]))
        self._s21_cards["Peak S21 (dB)"].setText(str(res["peak_s21"]))
        self._s21_cards["Target S21 (dB)"].setText(str(res["target_s21"]))
        self._s21_cards["Target Angle (°)"].setText(str(res["target_angle"]))
        self._s21_cards["Target Freq (GHz)"].setText(str(res["target_freq"]))
        self._embed_fig(res["fig"], self._s21_canvas_container)
        self._s21_status.setText(
            f"✓  R²={res['r2']}  |  Target S21={res['target_s21']} dB"
            f"  |  Peak S21={res['peak_s21']} dB")
        save_ml_result("S21 RF", "R2",       res["r2"])
        save_ml_result("S21 RF", "Peak_S21", res["peak_s21"])
        log_history("ML: S21 RF", f"R²={res['r2']}")

    # ─────────────────────────────────────────────────────────
    # TAB 4 — 3D
    # ─────────────────────────────────────────────────────────
    def _build_3d_tab(self):
        self._3d_combo = QComboBox()
        self._3d_combo.setMinimumWidth(280)
        self._3d_combo.setObjectName("combo")

        btn = QPushButton("▶  Train 3D Surface")
        btn.setObjectName("btn_primary")
        btn.setFixedHeight(36)
        btn.clicked.connect(self._run_3d)

        angle_lbl = QLabel("Angle (°):")
        angle_lbl.setObjectName("muted")
        self._3d_query_angle = QDoubleSpinBox()
        self._3d_query_angle.setRange(-180, 360)
        self._3d_query_angle.setValue(0.0)
        self._3d_query_angle.setSingleStep(5.0)
        self._3d_query_angle.setFixedWidth(75)

        freq_lbl = QLabel("Freq (GHz):")
        freq_lbl.setObjectName("muted")
        self._3d_query_freq = QDoubleSpinBox()
        self._3d_query_freq.setRange(0.001, 100.0)
        self._3d_query_freq.setValue(1.0)
        self._3d_query_freq.setSingleStep(0.5)
        self._3d_query_freq.setDecimals(3)
        self._3d_query_freq.setFixedWidth(85)

        query_btn = QPushButton("🌐  Radiation Pattern")
        query_btn.setObjectName("btn_secondary")
        query_btn.setFixedHeight(36)
        query_btn.clicked.connect(self._query_3d)

        self._3d_status = QLabel("Load files first. Training takes ~30 s.")
        self._3d_status.setObjectName("muted")

        ctrl = self._make_ctrl_bar(
            "3D File:", self._3d_combo, btn, self._3d_status,
            extra_widgets=[
                angle_lbl, self._3d_query_angle,
                freq_lbl, self._3d_query_freq,
                query_btn,
            ])
        w, mc, self._3d_canvas_container = self._make_tab_layout(ctrl)

        self._3d_cards = {}
        for title, color in [
            ("R² Score",            "#3FB950"),
            ("Train Points",        "#58A6FF"),
            ("Test Points",         "#D29922"),
            ("Peak Magnitude (dB)", "#BC8CFF"),
            ("Query Mag (dB)",      "#3FB950"),
            ("Query Angle (°)",     "#D29922"),
            ("Query Freq (GHz)",    "#58A6FF"),
        ]:
            card, val = _metric_card(title, color)
            mc.addWidget(card)
            self._3d_cards[title] = val
        mc.addStretch()
        return w

    def _run_3d(self):
        rec = self._get_record(self._3d_combo, "3D_AllFreq")
        if rec is None:
            self._3d_status.setText("⚠  Select a 3D AllFreq file.")
            return
        if "cube" not in rec:
            self._3d_status.setText("⚠  File not loaded as 3D AllFreq.")
            return
        cube    = rec["cube"]
        freqs   = rec["freqs"] / 1e9
        phi_azs = rec["phi_azs"]
        elevs   = rec["elevs"]
        elev0   = np.argmin(np.abs(elevs))
        matrix_3d = cube[:, elev0, :]   # (n_phi_az, n_freqs)

        self._3d_status.setText(
            "⏳  Training 3D Random Forest (100 estimators)… please wait ~30 s")
        w = MLWorker(run_3d_ml, {
            "freqs_ghz":  freqs,
            "angles_deg": phi_azs,
            "matrix_3d":  matrix_3d,
        })
        w.finished.connect(self._on_3d_done)
        w.error.connect(lambda e: self._3d_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _query_3d(self):
        rec = self._get_record(self._3d_combo, "3D_AllFreq")
        if rec is None:
            self._3d_status.setText("⚠  Select a 3D AllFreq file.")
            return
        if "cube" not in rec:
            self._3d_status.setText("⚠  File not loaded as 3D AllFreq.")
            return
        cube = rec["cube"]
        freqs = rec["freqs"] / 1e9
        phi_azs = rec["phi_azs"]
        elevs = rec["elevs"]
        elev0 = np.argmin(np.abs(elevs))
        matrix_3d = cube[:, elev0, :]

        self._3d_status.setText("⏳  Querying 3D radiation pattern…")
        w = MLWorker(query_3d_manual, {
            "freqs_ghz": freqs,
            "angles_deg": phi_azs,
            "matrix_3d": matrix_3d,
            "target_freq": self._3d_query_freq.value(),
            "target_angle": self._3d_query_angle.value(),
        })
        w.finished.connect(self._on_3d_query_done)
        w.error.connect(lambda e: self._3d_status.setText(f"❌ {e}"))
        w.start()
        self._workers.append(w)

    def _on_3d_done(self, res):
        if res.get("error"):
            self._3d_status.setText(f"❌ {res['error']}")
            return
        self._3d_cards["R² Score"].setText(str(res["r2"]))
        self._3d_cards["Train Points"].setText(str(res["n_train"]))
        self._3d_cards["Test Points"].setText(str(res["n_test"]))
        self._3d_cards["Peak Magnitude (dB)"].setText(str(res["peak_magnitude"]))
        self._embed_fig(res["fig"], self._3d_canvas_container)
        self._3d_status.setText(
            f"✓  R²={res['r2']}  |  Peak={res['peak_magnitude']} dB"
            f"  |  Train={res['n_train']}  Test={res['n_test']}")
        save_ml_result("3D RF", "R2",            res["r2"])
        save_ml_result("3D RF", "Peak_Magnitude", res["peak_magnitude"])
        log_history("ML: 3D RF", f"R²={res['r2']}")

    def _on_3d_query_done(self, res):
        if res.get("error"):
            self._3d_status.setText(f"❌ {res['error']}")
            return
        self._3d_cards["R² Score"].setText(str(res["r2"]))
        self._3d_cards["Peak Magnitude (dB)"].setText(str(res["pattern_peak"]))
        self._3d_cards["Query Mag (dB)"].setText(str(res["predicted_magnitude"]))
        self._3d_cards["Query Angle (°)"].setText(str(res["target_angle"]))
        self._3d_cards["Query Freq (GHz)"].setText(str(res["target_freq"]))
        self._embed_fig(res["fig"], self._3d_canvas_container)
        note = " extrapolated" if res["is_extrapolated"] else ""
        self._3d_status.setText(
            f"✓  {res['target_freq']} GHz / {res['target_angle']}°"
            f" → {res['predicted_magnitude']} dB  |  Pattern peak"
            f" {res['pattern_peak']} dB @ {res['pattern_peak_angle']}°{note}")
        save_ml_result("3D Manual Query", "Magnitude_dB",
                       res["predicted_magnitude"],
                       f"Freq={res['target_freq']}GHz Angle={res['target_angle']}deg")
        log_history("ML: 3D Query",
                    f"{res['target_freq']}GHz/{res['target_angle']}deg"
                    f" -> {res['predicted_magnitude']}dB")

    # ─────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────

    def _embed_fig(self, fig, container):
        """Replace container contents with matplotlib figure."""
        if fig is None:
            return
        lay = container.layout()
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w:
                w.deleteLater()
        canvas  = FigureCanvas(fig)
        toolbar = NavigationToolbar(canvas, container)
        toolbar.setObjectName("card")
        lay.addWidget(toolbar)
        lay.addWidget(canvas)
        canvas.draw()

    def _get_record(self, combo, dtype):
        valid = [r for r in self.file_records
                 if r["dtype"] == dtype and not r.get("error")]
        idx = combo.currentIndex()
        return valid[idx] if 0 <= idx < len(valid) else None

    def _refresh_all_combos(self):
        for combo, dtype in [
            (self._s11_combo,  "S11"),
            (self._gain_combo, "Gain"),
            (self._s21_combo,  "3D_AllFreq"),
            (self._3d_combo,   "3D_AllFreq"),
        ]:
            combo.clear()
            for r in self.file_records:
                if r["dtype"] == dtype and not r.get("error"):
                    combo.addItem(r["filename"])
            if combo.count() > 0:
                combo.setCurrentIndex(0)
