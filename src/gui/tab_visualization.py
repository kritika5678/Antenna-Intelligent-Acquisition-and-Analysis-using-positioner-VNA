"""
RF Intelligence Platform — Visualization Tab
Matplotlib embedded in PyQt6 with dark theme matching the UI
"""

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QTabWidget, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from core.radiation import (
    normalize_pattern_radius,
    resample_gain_cuts,
    spherical_surface_from_cuts,
    surface_from_1d_pattern,
)


MPL_STYLE = {
    "figure.facecolor":   "#111823",
    "axes.facecolor":     "#0A0E14",
    "axes.edgecolor":     "#1E293B",
    "axes.labelcolor":    "#94A3B8",
    "axes.titlecolor":    "#F8FAFC",
    "axes.titleweight":   "bold",
    "axes.grid":          True,
    "grid.color":         "#1E293B",
    "grid.linestyle":     "--",
    "grid.alpha":         0.7,
    "xtick.color":        "#64748B",
    "ytick.color":        "#64748B",
    "text.color":         "#F8FAFC",
    "legend.facecolor":   "#111823",
    "legend.edgecolor":   "#1E293B",
    "lines.linewidth":    2.5,
    "lines.antialiased":  True,
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Inter", "Roboto", "Segoe UI"],
}

COLORS = ["#38BDF8", "#10B981", "#F43F5E", "#F59E0B", "#A855F7", "#6366F1"]


def style_polar_axis(ax):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.patch.set_facecolor("#0A0E14")
    ax.tick_params(colors="#94A3B8", labelsize=9)
    ax.grid(color="#1E293B", alpha=0.75)
    ax.spines["polar"].set_color("#94A3B8")
    ax.title.set_color("#F8FAFC")


def styled_canvas(figsize=(10, 5)):
    with plt.rc_context(MPL_STYLE):
        fig = Figure(figsize=figsize, tight_layout=True)
    canvas = FigureCanvas(fig)
    canvas.setObjectName("card")
    return fig, canvas


class VisualizationTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []
        self._build_ui()

    def set_files(self, records):
        self.file_records = records
        self._refresh_selector()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(14)

        # ── Controls row ──────────────────────────────────────
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)

        self._file_combo = QComboBox()
        self._file_combo.setMinimumWidth(300)
        self._file_combo.setToolTip("Select file to visualize")
        ctrl.addWidget(QLabel("File:"))
        ctrl.addWidget(self._file_combo)

        self._plot_combo = QComboBox()
        self._plot_combo.addItems([
            "Auto (best for type)",
            "S11 — Magnitude + VSWR",
            "Gain — Radiation Pattern",
            "S21 — Transmission",
            "3D — Radiation Pattern (Polar)",
            "3D — Radiation Pattern Surface",
            "3D — Gain Heatmap (Az×Freq)",
            "3D — Gain vs Azimuth",
            "3D — Peak Gain vs Frequency",
            "All Files — Radiation Patterns",
        ])
        ctrl.addWidget(QLabel("Plot:"))
        ctrl.addWidget(self._plot_combo)

        plot_btn = QPushButton("📊  Plot")
        plot_btn.setObjectName("btn_primary")
        plot_btn.clicked.connect(self._plot)
        ctrl.addWidget(plot_btn)

        save_btn = QPushButton("💾  Save PNG")
        save_btn.setObjectName("btn_secondary")
        save_btn.clicked.connect(self._save_plot)
        ctrl.addWidget(save_btn)

        ctrl.addStretch()
        root.addLayout(ctrl)

        # ── Plot tabs ─────────────────────────────────────────
        self._tab = QTabWidget()
        self._tab.setStyleSheet("""
            QTabBar::tab { padding: 7px 16px; }
        """)

        # Main plot
        self._fig, self._canvas = styled_canvas((12, 6))
        wrap1 = QWidget()
        w1lay = QVBoxLayout(wrap1)
        w1lay.setContentsMargins(0, 0, 0, 0)
        self._toolbar = NavigationToolbar(self._canvas, self)
        self._toolbar.setObjectName("card")
        w1lay.addWidget(self._toolbar)
        w1lay.addWidget(self._canvas)
        self._tab.addTab(wrap1, "📈 Main Plot")

        # 3D surface (uses separate figure)
        self._fig3d, self._canvas3d = styled_canvas((12, 6))
        self._tab.addTab(self._canvas3d, "🌐 3D Surface")

        # All-files overview
        self._fig_all, self._canvas_all = styled_canvas((12, 5))
        wrap3 = QWidget()
        w3lay = QVBoxLayout(wrap3)
        w3lay.setContentsMargins(0, 0, 0, 0)
        self._toolbar_all = NavigationToolbar(self._canvas_all, self)
        self._toolbar_all.setObjectName("card")
        w3lay.addWidget(self._toolbar_all)
        w3lay.addWidget(self._canvas_all)
        self._tab.addTab(wrap3, "📊 All Files Overview")

        root.addWidget(self._tab, 1)

    # ── Helpers ───────────────────────────────────────────────

    def _refresh_selector(self):
        self._file_combo.clear()
        for r in self.file_records:
            if not r.get("error"):
                self._file_combo.addItem(f"{r['filename']}  [{r['dtype']}]")

    def _current_record(self):
        idx = self._file_combo.currentIndex()
        valid = [r for r in self.file_records if not r.get("error")]
        return valid[idx] if 0 <= idx < len(valid) else None

    def _plot(self):
        rec = self._current_record()
        if rec is None:
            return
        dtype     = rec["dtype"]
        plot_type = self._plot_combo.currentText()

        if "Auto" in plot_type:
            if dtype == "S11":           self._plot_s11(rec)
            elif dtype == "Gain":        self._plot_gain(rec)
            elif dtype == "S21":         self._plot_s21(rec)
            elif dtype in ("3D_AllFreq", "3D_SingleFreq"):
                self._plot_3d_heatmap(rec)
        elif "S11" in plot_type:         self._plot_s11(rec)
        elif "Gain" in plot_type:        self._plot_gain(rec)
        elif "S21" in plot_type:         self._plot_s21(rec)
        elif "Radiation Pattern Surface" in plot_type:
            self._plot_3d_radiation_surface(rec)
        elif "Radiation Pattern" in plot_type and dtype.startswith("3D"):
            self._plot_3d_polar(rec)
        elif "Heatmap" in plot_type:     self._plot_3d_heatmap(rec)
        elif "Azimuth" in plot_type:     self._plot_3d_az(rec)
        elif "Peak Gain" in plot_type:   self._plot_3d_peak(rec)
        elif "All Files" in plot_type:   self._plot_all_radiation_patterns()

        self._plot_overview()

    def _clear_fig(self):
        self._fig.clear()

    def _plot_s11(self, rec):
        self._clear_fig()
        if "data" not in rec:
            return
        df = rec.get("data_preprocessed", rec["data"])
        freq = df["Freq_GHz"].values
        s11  = df["S11_dB"].values
        gamma = np.minimum(np.abs(10 ** (s11 / 20)), 0.9999)
        vswr  = (1 + gamma) / (1 - gamma)

        ax1 = self._fig.add_subplot(1, 2, 1)
        ax1.plot(freq, s11, color=COLORS[0], lw=1.8, label="S11")
        ax1.axhline(-10, color=COLORS[2], lw=1.2, ls="--", label="−10 dB")
        best = np.argmin(s11)
        ax1.annotate(f"{freq[best]:.3f} GHz\n{s11[best]:.1f} dB",
                     xy=(freq[best], s11[best]),
                     xytext=(0, 20), textcoords="offset points",
                     arrowprops=dict(arrowstyle="->", color="#64748B"),
                     color="#F8FAFC", fontsize=9, ha="center",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#111823", ec="#1E293B"))
        ax1.fill_between(freq, -10, s11, where=(s11 <= -10),
                         alpha=0.15, color=COLORS[1])
        ax1.set_xlabel("Frequency (GHz)"); ax1.set_ylabel("S11 (dB)")
        ax1.set_title("Return Loss"); ax1.legend(fontsize=9)

        ax2 = self._fig.add_subplot(1, 2, 2)
        ax2.plot(freq, np.clip(vswr, 1, 20), color=COLORS[3], lw=1.8)
        ax2.axhline(2.0, color=COLORS[1], lw=1.2, ls="--", label="VSWR = 2")
        ax2.set_xlabel("Frequency (GHz)"); ax2.set_ylabel("VSWR")
        ax2.set_title("VSWR"); ax2.legend(fontsize=9); ax2.set_ylim(1)

        with plt.rc_context(MPL_STYLE):
            self._fig.patch.set_facecolor("#111823")
        self._canvas.draw()

    def _plot_gain(self, rec):
        self._clear_fig()
        if "data" not in rec:
            return
        df    = rec.get("data_preprocessed", rec["data"])
        angle = df["Angle_deg"].values
        gain  = df["Gain_dBi"].values
        radius = normalize_pattern_radius(gain)

        ax1 = self._fig.add_subplot(1, 2, 1)
        ax1.plot(angle, gain, "o-", color=COLORS[0], lw=1.8, ms=5)
        ax1.axhline(gain.max() - 3, color=COLORS[1], ls="--", label="−3 dB")
        ax1.set_xlabel("Angle (°)"); ax1.set_ylabel("Gain (dBi)")
        ax1.set_title("Gain Pattern"); ax1.legend(fontsize=9)

        ax2 = self._fig.add_subplot(1, 2, 2, projection="polar")
        theta = np.deg2rad(angle)
        ax2.plot(theta, radius, color=COLORS[1], lw=1.8)
        ax2.set_title("Normalised Polar Pattern", pad=14)
        style_polar_axis(ax2)

        self._draw_gain_3d_surface(angle, gain, rec["filename"])

        self._canvas.draw()

    def _plot_s21(self, rec):
        self._clear_fig()
        if "data" not in rec:
            return
        df   = rec.get("data_preprocessed", rec["data"])
        freq = df["Freq_GHz"].values
        s21  = df["S21_dB"].values

        ax1 = self._fig.add_subplot(1, 1, 1)
        ax1.plot(freq, s21, color=COLORS[4], lw=1.8)
        ax1.axhline(s21.max() - 3, color=COLORS[2], ls="--", label="Peak −3 dB")
        best = np.argmax(s21)
        ax1.annotate(f"{freq[best]:.3f} GHz\n{s21[best]:.1f} dB",
                     xy=(freq[best], s21[best]),
                     xytext=(0, -24), textcoords="offset points",
                     arrowprops=dict(arrowstyle="->", color="#64748B"),
                     color="#F8FAFC", fontsize=9, ha="center",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#111823", ec="#1E293B"))
        ax1.set_xlabel("Frequency (GHz)"); ax1.set_ylabel("S21 (dB)")
        ax1.set_title("S21 Transmission"); ax1.legend(fontsize=9)
        self._canvas.draw()

    def _plot_3d_heatmap(self, rec):
        self._clear_fig()
        if rec["dtype"] == "3D_AllFreq" and "cube" in rec:
            cube      = rec["cube"]
            freqs_ghz = rec["freqs"] / 1e9
            phi_azs   = rec["phi_azs"]
            elevs     = rec["elevs"]
            mask      = phi_azs < 360

            ax = self._fig.add_subplot(1, 1, 1)
            elev0 = np.argmin(np.abs(elevs))
            Z = cube[mask, elev0, :]
            im = ax.pcolormesh(freqs_ghz, phi_azs[mask], Z, cmap="jet", shading="auto")
            self._fig.colorbar(im, ax=ax, label="Gain (dBi)")
            ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel("Azimuth (°)")
            ax.set_title(f"Gain Heatmap — Elev={elevs[elev0]:.0f}°")
            self._canvas.draw()

            # 3D surface
            self._fig3d.clear()
            ax3 = self._fig3d.add_subplot(111, projection="3d")
            FG, PA = np.meshgrid(freqs_ghz, phi_azs[mask])
            ax3.plot_surface(FG, PA, Z, cmap="jet", alpha=0.85)
            ax3.set_xlabel("Freq (GHz)"); ax3.set_ylabel("Az (°)")
            ax3.set_zlabel("Gain (dBi)"); ax3.set_title("3D Gain Surface")
            ax3.patch.set_facecolor("#111823")
            self._canvas3d.draw()

        elif rec["dtype"] == "3D_SingleFreq" and "gains" in rec:
            ax = self._fig.add_subplot(1, 1, 1)
            im = ax.pcolormesh(rec["elevs"], rec["phi_azs"], rec["gains"],
                               cmap="jet", shading="auto")
            self._fig.colorbar(im, ax=ax, label="Gain (dBi)")
            ax.set_xlabel("Elevation (°)"); ax.set_ylabel("Azimuth (°)")
            ax.set_title(f"Gain @ {rec.get('freq_hz',0)/1e9:.3f} GHz")
            self._canvas.draw()

    def _plot_3d_az(self, rec):
        self._clear_fig()
        if "cube" not in rec:
            return
        cube      = rec["cube"]
        phi_azs   = rec["phi_azs"]
        freqs_ghz = rec["freqs"] / 1e9
        elevs     = rec["elevs"]

        ax = self._fig.add_subplot(1, 1, 1)
        SPOT = [freqs_ghz[0], freqs_ghz[len(freqs_ghz)//2], freqs_ghz[-1]]
        for si, sf in enumerate(SPOT):
            fi = np.argmin(np.abs(freqs_ghz - sf))
            elev0 = np.argmin(np.abs(elevs))
            ax.plot(phi_azs, cube[:, elev0, fi], color=COLORS[si],
                    lw=1.8, marker="o", ms=4, label=f"{sf:.2f} GHz")
        ax.set_xlabel("Azimuth (°)"); ax.set_ylabel("Gain (dBi)")
        ax.set_title("Gain vs Azimuth at Spot Frequencies")
        ax.legend(fontsize=9)
        self._canvas.draw()

    def _plot_3d_polar(self, rec):
        self._clear_fig()
        if rec["dtype"] == "3D_AllFreq" and "cube" in rec:
            cube = rec["cube"]
            phi_azs = rec["phi_azs"]
            freqs_ghz = rec["freqs"] / 1e9
            elevs = rec["elevs"]
            elev0 = np.argmin(np.abs(elevs))
            peak_vs_freq = cube.max(axis=(0, 1))
            freq_idx = int(np.argmax(peak_vs_freq))
            gain = cube[:, elev0, freq_idx]
            theta = np.deg2rad(phi_azs)
            title = f"Radiation Pattern @ {freqs_ghz[freq_idx]:.3f} GHz"
        elif rec["dtype"] == "3D_SingleFreq" and "gains" in rec:
            phi_azs = rec["phi_azs"]
            elevs = rec["elevs"]
            elev0 = np.argmin(np.abs(elevs))
            gain = rec["gains"][:, elev0]
            theta = np.deg2rad(phi_azs)
            title = f"Radiation Pattern @ {rec.get('freq_hz', 0)/1e9:.3f} GHz"
        else:
            self._show_plot_message(
                "Radiation pattern needs Gain or 3D angle data.")
            return

        radius = normalize_pattern_radius(gain)
        ax = self._fig.add_subplot(1, 1, 1, projection="polar")
        ax.plot(theta, radius, color=COLORS[0], lw=2.2)
        peak = int(np.nanargmax(gain))
        ax.scatter([theta[peak]], [radius[peak]],
                   color=COLORS[3], s=85, zorder=4, label="Peak")
        ax.set_title(title, pad=18)
        style_polar_axis(ax)
        ax.legend(fontsize=9, loc="lower right")
        self._plot_3d_radiation_surface(rec)
        self._canvas.draw()

    def _draw_surface(self, x, y, z, radius, title):
        self._fig3d.clear()
        ax = self._fig3d.add_subplot(111, projection="3d")
        color_values = radius - np.nanmin(radius)
        denom = np.nanmax(color_values)
        if denom > 0:
            color_values = color_values / denom
        surf = ax.plot_surface(
            x, y, z, facecolors=plt.cm.viridis(color_values),
            rstride=1, cstride=1, linewidth=0, antialiased=True,
            shade=False, alpha=0.96)
        surf.set_array(color_values.ravel())
        surf.set_cmap("viridis")
        ax.set_title(title, color="#C9D1D9", pad=14, fontweight="bold")
        ax.set_xlabel("X", color="#8B949E")
        ax.set_ylabel("Y", color="#8B949E")
        ax.set_zlabel("Z", color="#8B949E")
        ax.tick_params(colors="#8B949E")
        ax.set_box_aspect((1, 1, 0.75))
        ax.view_init(elev=24, azim=42)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.patch.set_facecolor("#161B22")
        cbar = self._fig3d.colorbar(surf, ax=ax, shrink=0.72, pad=0.08)
        cbar.set_label("Relative pattern strength", color="#C9D1D9")
        cbar.ax.tick_params(colors="#8B949E")
        self._tab.setCurrentIndex(1)
        self._canvas3d.draw()

    def _draw_gain_3d_surface(self, angle, gain, filename):
        x, y, z, radius = surface_from_1d_pattern(angle, gain)
        self._draw_surface(
            x, y, z, radius,
            f"Approx. 3D Radiation Surface — {filename[:32]}")

    def _plot_3d_radiation_surface(self, rec):
        if rec["dtype"] == "Gain" and "data" in rec:
            df = rec.get("data_preprocessed", rec["data"])
            self._draw_gain_3d_surface(
                df["Angle_deg"].values, df["Gain_dBi"].values,
                rec["filename"])
            return

        if rec["dtype"] == "3D_AllFreq" and "cube" in rec:
            cube = rec["cube"]
            peak_vs_freq = cube.max(axis=(0, 1))
            freq_idx = int(np.argmax(peak_vs_freq))
            azimuth, elevation, gain = resample_gain_cuts(
                rec["phi_azs"], rec["elevs"], cube[:, :, freq_idx])
            x, y, z, radius = spherical_surface_from_cuts(
                azimuth, elevation, gain)
            self._draw_surface(
                x, y, z, radius,
                f"3D Radiation Surface @ {rec['freqs'][freq_idx]/1e9:.3f} GHz")
            return

        if rec["dtype"] == "3D_SingleFreq" and "gains" in rec:
            azimuth, elevation, gain = resample_gain_cuts(
                rec["phi_azs"], rec["elevs"], rec["gains"])
            x, y, z, radius = spherical_surface_from_cuts(
                azimuth, elevation, gain)
            self._draw_surface(
                x, y, z, radius,
                f"3D Radiation Surface @ {rec.get('freq_hz', 0)/1e9:.3f} GHz")
            return

        self._show_plot_message("3D radiation surface needs Gain or 3D data.")

    def _plot_3d_peak(self, rec):
        self._clear_fig()
        if "cube" not in rec:
            return
        freqs_ghz      = rec["freqs"] / 1e9
        peak_vs_freq   = rec["cube"].max(axis=(0, 1))
        mean_vs_freq   = rec["cube"].mean(axis=(0, 1))

        ax = self._fig.add_subplot(1, 1, 1)
        ax.plot(freqs_ghz, peak_vs_freq, color=COLORS[0], lw=1.8, label="Peak")
        ax.plot(freqs_ghz, mean_vs_freq, color=COLORS[1], lw=1.4,
                ls="--", label="Mean")
        ax.set_xlabel("Frequency (GHz)"); ax.set_ylabel("Gain (dBi)")
        ax.set_title("Peak & Mean Gain vs Frequency")
        ax.legend(fontsize=9)
        self._canvas.draw()

    def _show_plot_message(self, text):
        self._clear_fig()
        ax = self._fig.add_subplot(1, 1, 1)
        ax.axis("off")
        ax.text(0.5, 0.5, text, ha="center", va="center",
                color="#8B949E", fontsize=13)
        self._canvas.draw()

    def _plot_all_radiation_patterns(self):
        self._clear_fig()
        eligible = [r for r in self.file_records
                    if not r.get("error") and r["dtype"] in (
                        "Gain", "3D_AllFreq", "3D_SingleFreq")]
        if not eligible:
            self._show_plot_message(
                "No radiation-pattern files loaded. Use Gain or 3D datasets.")
            return

        shown = eligible[:6]
        n = len(shown)
        ncols = min(3, n)
        nrows = int(np.ceil(n / ncols))
        self._fig.suptitle("Radiation Patterns Across Loaded Files",
                           color="#C9D1D9", fontsize=13, fontweight="bold")

        for i, rec in enumerate(shown, start=1):
            ax = self._fig.add_subplot(nrows, ncols, i, projection="polar")
            if rec["dtype"] == "Gain":
                df = rec.get("data_preprocessed", rec["data"])
                theta = np.deg2rad(df["Angle_deg"].values)
                gain = df["Gain_dBi"].values
                label = rec["filename"][:24]
            elif rec["dtype"] == "3D_AllFreq":
                cube = rec["cube"]
                elev0 = np.argmin(np.abs(rec["elevs"]))
                peak_vs_freq = cube.max(axis=(0, 1))
                freq_idx = int(np.argmax(peak_vs_freq))
                theta = np.deg2rad(rec["phi_azs"])
                gain = cube[:, elev0, freq_idx]
                label = f"{rec['filename'][:18]} @ {rec['freqs'][freq_idx]/1e9:.2f} GHz"
            else:
                elev0 = np.argmin(np.abs(rec["elevs"]))
                theta = np.deg2rad(rec["phi_azs"])
                gain = rec["gains"][:, elev0]
                label = rec["filename"][:24]

            radius = normalize_pattern_radius(gain)
            ax.plot(theta, radius, color=COLORS[(i - 1) % len(COLORS)], lw=1.9)
            ax.set_title(label, fontsize=9, pad=12)
            style_polar_axis(ax)

        self._canvas.draw()

    def _plot_overview(self):
        self._fig_all.clear()
        s11_recs  = [r for r in self.file_records
                     if r["dtype"] == "S11" and "data" in r and not r.get("error")]
        gain_recs = [r for r in self.file_records
                     if r["dtype"] == "Gain" and "data" in r and not r.get("error")]

        if not s11_recs and not gain_recs:
            return

        ncols = int(bool(s11_recs)) + int(bool(gain_recs))
        col = 1
        if s11_recs:
            ax = self._fig_all.add_subplot(1, ncols, col)
            for i, r in enumerate(s11_recs[:6]):
                df = r.get("data_preprocessed", r["data"])
                ax.plot(df["Freq_GHz"], df["S11_dB"],
                        color=COLORS[i % len(COLORS)], lw=1.4,
                        label=r["filename"][:18], alpha=0.85)
            ax.axhline(-10, color="#888", ls="--", lw=0.8)
            ax.set_xlabel("Freq (GHz)"); ax.set_ylabel("S11 (dB)")
            ax.set_title("All S11 Files"); ax.legend(fontsize=7)
            col += 1

        if gain_recs:
            ax = self._fig_all.add_subplot(1, ncols, col)
            for i, r in enumerate(gain_recs[:6]):
                df = r.get("data_preprocessed", r["data"])
                ax.plot(df["Angle_deg"], df["Gain_dBi"],
                        color=COLORS[i % len(COLORS)], lw=1.4,
                        label=r["filename"][:18], alpha=0.85)
            ax.set_xlabel("Angle (°)"); ax.set_ylabel("Gain (dBi)")
            ax.set_title("All Gain Files"); ax.legend(fontsize=7)

        self._canvas_all.draw()

    def _save_plot(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Plot", "plot.png", "PNG Image (*.png);;PDF (*.pdf)")
        if path:
            self._fig.savefig(path, dpi=150, bbox_inches="tight",
                              facecolor="#161B22")
