"""
RF Intelligence Platform — Interactive Visualization Tab
=========================================================
This tab is the bridge between the GUI and the Plotly engine.

How it works:
1. User selects a file from the dropdown
2. User picks which plot type they want
3. User clicks a button
4. We call the matching function in plotly_engine.py
5. Browser opens with the interactive chart

Each button maps to one plotly_engine function.
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QGridLayout, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt

# Import all our Plotly plot functions
from core.plotly_engine import (
    plot_s11_interactive,
    plot_gain_interactive,
    plot_3d_allfreq_interactive,
    plot_3d_singlefreq_interactive,
    plot_multifile_overlay,
    plot_frequency_animation,
)
from core.engine import log_history


class InteractiveVizTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []   # list of loaded file dicts from UploadTab
        self._build_ui()

    def set_files(self, records):
        """Called by MainWindow whenever new files are loaded."""
        self.file_records = records
        self._refresh_dropdowns()

    # ─────────────────────────────────────────────────────────
    # UI CONSTRUCTION
    # ─────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(20)

        # ── Info banner ───────────────────────────────────────
        banner = QFrame()
        banner.setObjectName("insight_box")
        banner_lay = QHBoxLayout(banner)
        banner_lay.setContentsMargins(16, 12, 16, 12)
        info = QLabel(
            "🌐  Interactive plots open in your browser — hover, zoom, pan, rotate freely.\n"
            "    Each chart is saved as a standalone HTML file you can share with anyone."
        )
        info.setObjectName("info_text")
        info.setWordWrap(True)
        banner_lay.addWidget(info)
        root.addWidget(banner)

        # ── File selector ─────────────────────────────────────
        sel_row = QHBoxLayout()
        sel_lbl = QLabel("Selected File:")
        sel_lbl.setObjectName("muted")
        sel_row.addWidget(sel_lbl)

        self._file_combo = QComboBox()
        self._file_combo.setMinimumWidth(380)
        self._file_combo.currentIndexChanged.connect(self._on_file_changed)
        sel_row.addWidget(self._file_combo)
        sel_row.addStretch()

        # Type indicator badge
        self._type_badge = QLabel("—")
        self._type_badge.setObjectName("tag_blue")
        self._type_badge.setFixedWidth(120)
        self._type_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sel_row.addWidget(self._type_badge)
        root.addLayout(sel_row)

        # ── Plot cards grid ───────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("scroll_area")

        scroll_widget = QWidget()
        grid = QGridLayout(scroll_widget)
        grid.setSpacing(16)
        grid.setContentsMargins(0, 0, 0, 0)

        # Define all plot cards
        # Format: (title, subtitle, description, icon, button_label, handler_method)
        self._cards_def = [
            (
                "S11 Return Loss",
                "For S11 files",
                "Two-panel chart:\n• S11 magnitude vs frequency\n• VSWR vs frequency\n"
                "• Auto-detected resonances\n• Bandwidth shading\n• Hover for exact values",
                "📡",
                "Open S11 Plot →",
                self._open_s11
            ),
            (
                "Gain Pattern",
                "For Gain files",
                "Two-panel chart:\n• Rectangular: angle vs gain (dBi)\n"
                "• Polar: radiation pattern view\n• HPBW region highlighted\n"
                "• Peak annotated\n• Toggle with legend",
                "📶",
                "Open Gain Plot →",
                self._open_gain
            ),
            (
                "3D Gain Heatmap",
                "For 3D AllFreq files",
                "Gain heatmap:\n• X-axis = Frequency (GHz)\n• Y-axis = Azimuth (°)\n"
                "• Color = Gain (dBi)\n• Hover shows exact freq+az+gain\n"
                "• Full zoom and pan",
                "🌡️",
                "Open Heatmap →",
                self._open_3d_heatmap
            ),
            (
                "3D Surface Plot",
                "For 3D AllFreq files",
                "Rotatable 3D surface:\n• X = Frequency, Y = Azimuth, Z = Gain\n"
                "• Drag to rotate in any direction\n• Scroll to zoom\n"
                "• Color-coded by gain value\n• Most visually impressive!",
                "🌐",
                "Open 3D Surface →",
                self._open_3d_surface
            ),
            (
                "Peak Gain vs Frequency",
                "For 3D AllFreq files",
                "Line chart:\n• Peak gain across all directions per frequency\n"
                "• Mean gain at boresight\n• Best frequency annotated\n"
                "• Compare peak vs mean performance",
                "📈",
                "Open Freq Plot →",
                self._open_3d_peak
            ),
            (
                "Frequency Sweep Animation",
                "For 3D AllFreq files",
                "Animated pattern:\n• Press ▶ Play button\n"
                "• Watch pattern change across 1–18 GHz\n"
                "• Drag slider to any frequency\n• Most impressive demo feature!",
                "🎬",
                "Open Animation →",
                self._open_animation
            ),
            (
                "Single Frequency Pattern",
                "For 3DRadPat files",
                "Pattern at one frequency:\n• Heatmap: Az × Elevation\n"
                "• Polar: all 3 elevation cuts overlaid\n"
                "• Toggle each cut in legend\n• Hover for exact az+elev+gain",
                "🔵",
                "Open Single Freq →",
                self._open_singlefreq
            ),
            (
                "Multi-File S11 Overlay",
                "Compares all S11 files",
                "All S11 files on one chart:\n• Each file = different color\n"
                "• Click legend to show/hide\n• Compare resonances side by side\n"
                "• Ideal for design iteration comparison",
                "📊",
                "Open S11 Overlay →",
                lambda: self._open_multifile("S11")
            ),
            (
                "Multi-File Gain Overlay",
                "Compares all Gain files",
                "All Gain files on one chart:\n• Each file = different color\n"
                "• Click legend to show/hide\n• Compare beam shapes\n"
                "• See how patterns differ across designs",
                "📉",
                "Open Gain Overlay →",
                lambda: self._open_multifile("Gain")
            ),
        ]

        # Create a card widget for each plot type
        for i, (title, sub, desc, icon, btn_lbl, handler) in enumerate(self._cards_def):
            card = self._make_plot_card(title, sub, desc, icon, btn_lbl, handler)
            grid.addWidget(card, i // 3, i % 3)

        scroll.setWidget(scroll_widget)
        root.addWidget(scroll, 1)

        # ── Status bar ────────────────────────────────────────
        self._status = QLabel("Select a file above then click any plot button.")
        self._status.setObjectName("muted_small")
        root.addWidget(self._status)

    def _make_plot_card(self, title, subtitle, description, icon, btn_label, handler):
        """
        Creates one plot-type card widget.
        Each card shows: icon, title, subtitle, description, and a launch button.
        """
        frame = QFrame()
        frame.setObjectName("card")
        frame.setMinimumHeight(220)
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(8)

        # Icon + title row
        top = QHBoxLayout()
        icon_lbl = QLabel(icon)
        icon_lbl.setObjectName("icon_large")
        icon_lbl.setFixedWidth(32)
        top.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        t = QLabel(title)
        t.setObjectName("h4")
        s = QLabel(subtitle)
        s.setObjectName("muted_small")
        title_col.addWidget(t)
        title_col.addWidget(s)
        top.addLayout(title_col)
        top.addStretch()
        lay.addLayout(top)

        # Divider
        div = QFrame()
        div.setFixedHeight(1)
        div.setObjectName("divider_line")
        lay.addWidget(div)

        # Description
        desc_lbl = QLabel(description)
        desc_lbl.setObjectName("muted_small")
        desc_lbl.setWordWrap(True)
        lay.addWidget(desc_lbl)
        lay.addStretch()

        # Launch button
        btn = QPushButton(btn_label)
        btn.setObjectName("btn_primary")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(handler)
        lay.addWidget(btn)

        return frame

    # ─────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────

    def _refresh_dropdowns(self):
        """Rebuild the file selector from current file_records."""
        self._file_combo.clear()
        for r in self.file_records:
            if not r.get("error"):
                self._file_combo.addItem(
                    f"{r['filename']}   [{r['dtype']}]")
        self._on_file_changed()

    def _on_file_changed(self):
        """Update the type badge when a different file is selected."""
        rec = self._current_record()
        if rec:
            self._type_badge.setText(rec["dtype"])
            # Color code by type
            colors = {
                "S11":           "tag_blue",
                "Gain":          "tag_green",
                "S21":           "tag_yellow",
                "3D_AllFreq":    "tag_blue",
                "3D_SingleFreq": "tag_blue",
            }
            self._type_badge.setObjectName(colors.get(rec["dtype"], "tag_blue"))
            self._type_badge.setStyle(self._type_badge.style())

    def _current_record(self):
        """Return the currently selected file record dict."""
        idx   = self._file_combo.currentIndex()
        valid = [r for r in self.file_records if not r.get("error")]
        return valid[idx] if 0 <= idx < len(valid) else None

    def _set_status(self, msg, color="#3FB950"):
        self._status.setText(msg)
        self._status.setStyleSheet(
            f"color:{color}; font-size:12px; padding:4px 0;")

    # ─────────────────────────────────────────────────────────
    # PLOT LAUNCHERS — each calls a function from plotly_engine
    # ─────────────────────────────────────────────────────────

    def _open_s11(self):
        """Launch interactive S11 plot in browser."""
        rec = self._current_record()
        if not rec or rec["dtype"] != "S11" or "data" not in rec:
            self._set_status("⚠  Select an S11 file first.", "#F85149")
            return
        df = rec.get("data_preprocessed", rec["data"])
        self._set_status("⏳  Opening S11 plot in browser...")
        plot_s11_interactive(df, rec["filename"])
        self._set_status(f"✓  S11 interactive plot opened: {rec['filename']}")
        log_history("Plotly: S11", rec["filename"])

    def _open_gain(self):
        """Launch interactive Gain pattern plot."""
        rec = self._current_record()
        if not rec or rec["dtype"] != "Gain" or "data" not in rec:
            self._set_status("⚠  Select a Gain file first.", "#F85149")
            return
        df = rec.get("data_preprocessed", rec["data"])
        self._set_status("⏳  Opening gain pattern in browser...")
        plot_gain_interactive(df, rec["filename"])
        self._set_status(f"✓  Gain pattern opened: {rec['filename']}")
        log_history("Plotly: Gain", rec["filename"])

    def _open_3d_heatmap(self):
        """Launch 3D heatmap (azimuth × frequency)."""
        rec = self._current_record()
        if not rec or rec["dtype"] != "3D_AllFreq" or "cube" not in rec:
            self._set_status("⚠  Select a 3D AllFreq file first.", "#F85149")
            return
        self._set_status("⏳  Generating heatmap (may take a moment)...")
        plot_3d_allfreq_interactive(
            rec["freqs"], rec["elevs"], rec["phi_azs"], rec["cube"],
            rec["filename"]
        )
        # Note: above opens 3 browser tabs (heatmap, peak vs freq, 3D surface)
        self._set_status("✓  Heatmap + Peak Gain + 3D Surface opened (3 tabs)")
        log_history("Plotly: 3D Heatmap", rec["filename"])

    def _open_3d_surface(self):
        """
        Launch only the 3D surface plot.
        Reuses the same function but we only want the surface.
        We call plot_3d_allfreq_interactive which opens all 3 tabs.
        """
        self._open_3d_heatmap()   # opens all 3 including surface

    def _open_3d_peak(self):
        """Launch peak gain vs frequency chart."""
        self._open_3d_heatmap()   # opens all 3 including peak vs freq

    def _open_animation(self):
        """Launch the frequency sweep animation."""
        rec = self._current_record()
        if not rec or rec["dtype"] != "3D_AllFreq" or "cube" not in rec:
            self._set_status("⚠  Select a 3D AllFreq file first.", "#F85149")
            return
        self._set_status("⏳  Building animation (135 frames)... please wait ~5s")
        plot_frequency_animation(
            rec["freqs"], rec["elevs"], rec["phi_azs"], rec["cube"],
            rec["filename"]
        )
        self._set_status("✓  Animation opened in browser — press ▶ Play!")
        log_history("Plotly: Animation", rec["filename"])

    def _open_singlefreq(self):
        """Launch single-frequency 3D pattern plot."""
        rec = self._current_record()
        if not rec or rec["dtype"] != "3D_SingleFreq" or "gains" not in rec:
            self._set_status("⚠  Select a 3D SingleFreq file first.", "#F85149")
            return
        self._set_status("⏳  Opening single-frequency pattern...")
        plot_3d_singlefreq_interactive(
            rec["phi_azs"], rec["elevs"], rec["gains"],
            rec.get("freq_hz", 0), rec["filename"]
        )
        self._set_status(f"✓  Pattern opened: {rec['filename']}")
        log_history("Plotly: 3D Single", rec["filename"])

    def _open_multifile(self, dtype):
        """Launch multi-file overlay comparing all files of given type."""
        matching = [r for r in self.file_records
                    if r["dtype"] == dtype and not r.get("error")]
        if not matching:
            self._set_status(
                f"⚠  No {dtype} files loaded yet.", "#F85149")
            return
        self._set_status(f"⏳  Overlaying {len(matching)} {dtype} files...")
        plot_multifile_overlay(self.file_records, dtype=dtype)
        self._set_status(
            f"✓  {dtype} overlay opened: {len(matching)} files compared")
        log_history(f"Plotly: {dtype} Overlay", f"{len(matching)} files")
