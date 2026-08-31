"""
RF Intelligence Platform — Plotly Interactive Engine
=====================================================
This module generates interactive Plotly charts for each data type.

WHY PLOTLY?
- Matplotlib = static image (like a photo)
- Plotly     = interactive HTML (like a web app)
  → hover to see exact values
  → zoom / pan with mouse
  → 3D rotation
  → save as shareable HTML

HOW IT WORKS:
1. We build a Plotly "figure" object (like a blueprint)
2. We write it to an HTML file using plotly.offline.plot()
3. We open that HTML file in the default browser
4. User sees fully interactive chart

Each function below handles one data type.
"""

import os
import numpy as np
import tempfile
import webbrowser

# plotly.graph_objects = low-level, full control over every element
import plotly.graph_objects as go

# plotly.subplots = lets us put multiple charts side by side
from plotly.subplots import make_subplots

# offline.plot = saves figure as HTML file (no internet needed)
import plotly.offline as pyo

from scipy.signal import find_peaks, savgol_filter


# ─────────────────────────────────────────────────────────────
# THEME CONSTANTS
# Match the dark theme of our PyQt6 GUI
# ─────────────────────────────────────────────────────────────

BG_COLOR    = "rgba(10, 14, 20, 0.95)"   # almost transparent black
PAPER_COLOR = "rgba(17, 24, 35, 0.95)"   # plot area background
GRID_COLOR  = "#1E293B"   # gridline color
TEXT_COLOR  = "#F8FAFC"   # labels and titles
BLUE        = "#38BDF8"   # primary accent
GREEN       = "#10B981"   # good / positive
RED         = "#F43F5E"   # bad / threshold
ORANGE      = "#F59E0B"   # warning / secondary
PURPLE      = "#A855F7"   # tertiary
CYAN        = "#6366F1"   # fourth color

# This dict is applied to every figure we create
# It controls the overall look of every chart
LAYOUT_THEME = dict(
    paper_bgcolor = PAPER_COLOR,  # outer area color
    plot_bgcolor  = BG_COLOR,     # inner plot area color
    font          = dict(color=TEXT_COLOR, family="Inter, Roboto, sans-serif", size=13),
    margin        = dict(l=70, r=50, t=70, b=70),
    hoverlabel    = dict(
        bgcolor   = "rgba(17, 24, 35, 0.9)",
        bordercolor = "#38BDF8",
        font_size = 14,
        font_family = "Inter, sans-serif"
    ),
    legend = dict(
        bgcolor     = "rgba(17, 24, 35, 0.8)",
        bordercolor = "#1E293B",
        borderwidth = 1,
        font        = dict(color=TEXT_COLOR, size=12)
    ),
)

# Axis styling applied to every x and y axis
AXIS_STYLE = dict(
    gridcolor    = GRID_COLOR,
    gridwidth    = 1,
    zerolinecolor= "#334155",
    linecolor    = "#1E293B",
    tickfont     = dict(color="#94A3B8", size=12),
    title_font   = dict(color=TEXT_COLOR, size=14),
)


# ─────────────────────────────────────────────────────────────
# HELPER: Save figure to HTML and open in browser
# ─────────────────────────────────────────────────────────────

def launch(fig, title="rf_plot"):
    """
    Save the Plotly figure as a temporary HTML file
    and open it in the default web browser.

    Why temp file?
    - We don't want to litter the project folder with HTML files
    - tempfile creates it in system temp directory automatically
    - It gets cleaned up by the OS eventually
    """
    # Create a temp file with .html extension
    tmp = tempfile.NamedTemporaryFile(
        suffix=".html",
        prefix=f"rf_{title}_",
        delete=False      # don't delete immediately — browser needs to read it
    )
    path = tmp.name
    tmp.close()

    # Write the complete interactive HTML to the file
    # include_plotlyjs=True  → embeds Plotly JS library inside HTML
    #                          (works offline, file is ~3MB)
    pyo.plot(fig, filename=path, auto_open=False, include_plotlyjs=True)

    # Open in default browser (Chrome / Edge / Firefox)
    webbrowser.open(f"file:///{path}")
    return path


# ─────────────────────────────────────────────────────────────
# PLOT 1: S11 — Return Loss & VSWR
# ─────────────────────────────────────────────────────────────

def plot_s11_interactive(df, filename=""):
    """
    Creates a two-panel interactive S11 chart:
    - Left panel:  S11 (dB) vs Frequency with -10 dB threshold
    - Right panel: VSWR vs Frequency

    Parameters
    ----------
    df       : pandas DataFrame with columns [Freq_GHz, S11_dB]
    filename : string, shown in chart title
    """

    freq = df["Freq_GHz"].values
    s11  = df["S11_dB"].values

    # ── Compute derived quantities ────────────────────────────

    # Reflection coefficient Γ = 10^(S11/20)  [linear scale]
    gamma = np.minimum(np.abs(10 ** (s11 / 20.0)), 0.9999)

    # VSWR = (1+|Γ|) / (1-|Γ|)
    vswr = (1 + gamma) / (1 - gamma)

    # Smooth S11 with Savitzky-Golay filter for cleaner look
    # window=21, poly=3 → smooths noise while preserving peaks
    win = min(21, len(s11) // 5 * 2 + 1)
    win = win if win % 2 == 1 and win >= 5 else 5
    s11_smooth = savgol_filter(s11, win, 3)

    # Find resonant frequencies = local minima of S11
    # find_peaks on -s11 because find_peaks looks for maxima
    peaks_idx, _ = find_peaks(-s11, prominence=2.0, distance=10)

    # Bandwidth regions where S11 <= -10 dB
    below = s11 <= -10.0
    transitions = np.diff(below.astype(int))
    starts = list(np.where(transitions == 1)[0] + 1)
    ends   = list(np.where(transitions == -1)[0] + 1)
    if below[0]:  starts = [0] + starts
    if below[-1]: ends   = ends + [len(below)-1]

    # ── Build figure with 2 subplots side by side ─────────────
    # specs=[[{"type":"xy"}, {"type":"xy"}]] means both are regular x-y plots
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Return Loss  (S11)", "VSWR"),
        horizontal_spacing=0.12
    )

    # ── LEFT PANEL: S11 ───────────────────────────────────────

    # Raw S11 data — faint line behind smooth
    fig.add_trace(go.Scatter(
        x=freq, y=s11,
        mode="lines",
        name="S11 raw",
        line=dict(color=BLUE, width=1, dash="dot"),
        opacity=0.35,
        hovertemplate="Freq: %{x:.4f} GHz<br>S11: %{y:.2f} dB<extra></extra>"
    ), row=1, col=1)

    # Smoothed S11 — main visible line
    fig.add_trace(go.Scatter(
        x=freq, y=s11_smooth,
        mode="lines",
        name="S11 smoothed",
        line=dict(color=BLUE, width=2.5),
        hovertemplate="Freq: %{x:.4f} GHz<br>S11: %{y:.2f} dB<extra></extra>"
    ), row=1, col=1)

    # -10 dB threshold horizontal line
    fig.add_hline(
        y=-10, line_dash="dash", line_color=RED,
        line_width=1.5,
        annotation_text="-10 dB threshold",
        annotation_font_color=RED,
        annotation_position="bottom right",
        row=1, col=1
    )

    # Shade the matched bandwidth regions green
    for s, e in zip(starts, ends):
        fig.add_vrect(
            x0=freq[s], x1=freq[e],
            fillcolor=GREEN, opacity=0.10,
            layer="below", line_width=0,
            row=1, col=1
        )

    # Mark resonant frequency peaks with orange dots
    for idx in peaks_idx:
        fig.add_trace(go.Scatter(
            x=[freq[idx]], y=[s11[idx]],
            mode="markers+text",
            name=f"Resonance {freq[idx]:.3f} GHz",
            marker=dict(color=ORANGE, size=10, symbol="star"),
            text=[f"{freq[idx]:.3f} GHz<br>{s11[idx]:.1f} dB"],
            textposition="top center",
            textfont=dict(color=ORANGE, size=10),
            hovertemplate=(f"Resonance<br>Freq: {freq[idx]:.4f} GHz"
                           f"<br>S11: {s11[idx]:.2f} dB<extra></extra>")
        ), row=1, col=1)

    # ── RIGHT PANEL: VSWR ─────────────────────────────────────

    fig.add_trace(go.Scatter(
        x=freq, y=np.clip(vswr, 1, 20),
        mode="lines",
        name="VSWR",
        line=dict(color=ORANGE, width=2.5),
        fill="tozeroy",
        fillcolor="rgba(210,153,34,0.07)",
        hovertemplate="Freq: %{x:.4f} GHz<br>VSWR: %{y:.3f}<extra></extra>"
    ), row=1, col=2)

    # VSWR=2 corresponds to -10 dB (S11) — industry standard threshold
    fig.add_hline(
        y=2.0, line_dash="dash", line_color=GREEN,
        line_width=1.5,
        annotation_text="VSWR = 2  (acceptable)",
        annotation_font_color=GREEN,
        row=1, col=2
    )

    # ── Apply theme and axis labels ───────────────────────────
    fig.update_layout(
        title=dict(
            text=f"S11 Analysis — {filename}",
            font=dict(size=16, color=TEXT_COLOR)
        ),
        **LAYOUT_THEME
    )
    fig.update_xaxes(title_text="Frequency (GHz)", **AXIS_STYLE)
    fig.update_yaxes(title_text="S11 (dB)", row=1, col=1, **AXIS_STYLE)
    fig.update_yaxes(title_text="VSWR", row=1, col=2, rangemode="tozero", **AXIS_STYLE)

    launch(fig, "s11")
    return fig


# ─────────────────────────────────────────────────────────────
# PLOT 2: Gain — Radiation Pattern (Rectangular + Polar)
# ─────────────────────────────────────────────────────────────

def plot_gain_interactive(df, filename=""):
    """
    Two-panel gain pattern chart:
    - Left:  Rectangular (angle vs gain in dB)
    - Right: Polar plot (standard radiation pattern view)

    The polar plot is how antenna engineers ALWAYS present
    radiation patterns — it shows beam shape visually.
    """

    angle = df["Angle_deg"].values
    gain  = df["Gain_dBi"].values

    # Normalize: subtract peak so max = 0 dB
    # This is standard practice for pattern comparison
    gain_norm = gain - gain.max()

    # Find -3 dB points (half-power beamwidth)
    peak_idx  = np.argmax(gain)
    half_power = gain[peak_idx] - 3.0
    lo = hi = None
    for i in range(peak_idx, 0, -1):
        if gain[i] <= half_power: lo = angle[i]; break
    for i in range(peak_idx, len(gain)):
        if gain[i] <= half_power: hi = angle[i]; break

    # ── Build figure ──────────────────────────────────────────
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=("Gain vs Angle (Rectangular)", "Radiation Pattern (Polar)"),
        horizontal_spacing=0.1
    )

    # ── LEFT: Rectangular plot ────────────────────────────────
    fig.add_trace(go.Scatter(
        x=angle, y=gain,
        mode="lines+markers",
        name="Gain",
        line=dict(color=GREEN, width=2.5),
        marker=dict(color=GREEN, size=6),
        hovertemplate="Angle: %{x:.2f}°<br>Gain: %{y:.3f} dBi<extra></extra>"
    ), row=1, col=1)

    # Mark peak
    fig.add_trace(go.Scatter(
        x=[angle[peak_idx]], y=[gain[peak_idx]],
        mode="markers+text",
        name=f"Peak {gain[peak_idx]:.2f} dBi",
        marker=dict(color=ORANGE, size=12, symbol="star"),
        text=[f"Peak: {gain[peak_idx]:.2f} dBi<br>@ {angle[peak_idx]:.2f}°"],
        textposition="bottom right",
        textfont=dict(color=ORANGE, size=11),
    ), row=1, col=1)

    # -3 dB horizontal line
    fig.add_hline(
        y=half_power, line_dash="dash", line_color=RED,
        line_width=1.5,
        annotation_text=f"-3 dB  ({half_power:.2f} dBi)",
        annotation_font_color=RED,
        row=1, col=1
    )

    # Shade HPBW region
    if lo and hi:
        fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=GREEN, opacity=0.10,
            layer="below", line_width=0,
            annotation_text=f"HPBW = {hi-lo:.2f}°",
            annotation_font_color=GREEN,
            row=1, col=1
        )

    # ── RIGHT: Polar plot ─────────────────────────────────────
    # Polar plots need angle in degrees and radius as gain
    # We use normalized gain + offset so it stays positive
    offset = 30  # shift up so all values positive on polar
    fig.add_trace(go.Scatterpolar(
        r     = gain_norm + offset,
        theta = angle,
        mode  = "lines",
        name  = "Normalised Pattern",
        line  = dict(color=BLUE, width=2.5),
        fill  = "toself",
        fillcolor = "rgba(88,166,255,0.08)",
        hovertemplate="Angle: %{theta:.1f}°<br>Norm Gain: %{r:.1f} dB<extra></extra>"
    ), row=1, col=2)

    fig.update_layout(
        title=dict(
            text=f"Gain Pattern Analysis — {filename}",
            font=dict(size=16, color=TEXT_COLOR)
        ),
        polar=dict(
            bgcolor=BG_COLOR,
            angularaxis=dict(
                tickfont=dict(color="#8B949E"),
                linecolor="#30363D",
                gridcolor=GRID_COLOR,
                direction="clockwise",
                rotation=90
            ),
            radialaxis=dict(
                tickfont=dict(color="#8B949E"),
                gridcolor=GRID_COLOR,
                linecolor="#30363D"
            )
        ),
        **LAYOUT_THEME
    )
    fig.update_xaxes(title_text="Angle (degrees)", **AXIS_STYLE, row=1, col=1)
    fig.update_yaxes(title_text="Gain (dBi)", **AXIS_STYLE, row=1, col=1)

    launch(fig, "gain")
    return fig


# ─────────────────────────────────────────────────────────────
# PLOT 3: 3D AllFreq — Heatmap + Surface + Peak vs Freq
# ─────────────────────────────────────────────────────────────

def plot_3d_allfreq_interactive(freqs, elevs, phi_azs, cube, filename=""):
    """
    Three-panel interactive 3D pattern chart:
    - Panel 1: Gain heatmap (Azimuth × Frequency) at boresight elevation
    - Panel 2: Peak gain vs frequency across all directions
    - Panel 3: Fully interactive 3D surface (rotatable!)

    cube shape: (n_phi_az, n_elevs, n_freqs)
    """

    freqs_ghz = freqs / 1e9
    elev0_idx = np.argmin(np.abs(elevs))   # index of elevation closest to 0°
    mask      = phi_azs < 360              # remove duplicate 360°=0°

    # Derived arrays
    peak_gain  = cube.max(axis=(0, 1))     # max gain per frequency
    mean_gain  = cube[:, elev0_idx, :].mean(axis=0)  # mean at boresight
    Z_heat     = cube[mask, elev0_idx, :]  # heatmap: phi_az × freq
    phi_plot   = phi_azs[mask]

    # ── Figure 1: Heatmap ─────────────────────────────────────
    fig1 = go.Figure()
    fig1.add_trace(go.Heatmap(
        x=freqs_ghz,
        y=phi_plot,
        z=Z_heat,
        colorscale="Jet",
        colorbar=dict(
            title="Gain (dBi)",
            tickfont=dict(color=TEXT_COLOR),
            titlefont=dict(color=TEXT_COLOR)
        ),
        hovertemplate=(
            "Freq: %{x:.3f} GHz<br>"
            "Azimuth: %{y:.0f}°<br>"
            "Gain: %{z:.2f} dBi<extra></extra>"
        )
    ))
    fig1.update_layout(
        title=f"Gain Heatmap (Azimuth × Frequency) — {filename}",
        xaxis_title="Frequency (GHz)",
        yaxis_title="Azimuth (°)",
        **LAYOUT_THEME
    )
    fig1.update_xaxes(**AXIS_STYLE)
    fig1.update_yaxes(**AXIS_STYLE)
    launch(fig1, "3d_heatmap")

    # ── Figure 2: Peak gain vs frequency ──────────────────────
    best_idx = np.argmax(peak_gain)
    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=freqs_ghz, y=peak_gain,
        mode="lines",
        name="Peak Gain",
        line=dict(color=BLUE, width=2.5),
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.07)",
        hovertemplate="Freq: %{x:.4f} GHz<br>Peak Gain: %{y:.3f} dBi<extra></extra>"
    ))
    fig2.add_trace(go.Scatter(
        x=freqs_ghz, y=mean_gain,
        mode="lines",
        name="Mean Gain (boresight)",
        line=dict(color=GREEN, width=2, dash="dash"),
        hovertemplate="Freq: %{x:.4f} GHz<br>Mean Gain: %{y:.3f} dBi<extra></extra>"
    ))

    # Mark best frequency
    fig2.add_trace(go.Scatter(
        x=[freqs_ghz[best_idx]], y=[peak_gain[best_idx]],
        mode="markers+text",
        name=f"Best: {peak_gain[best_idx]:.2f} dBi",
        marker=dict(color=ORANGE, size=12, symbol="star"),
        text=[f"{freqs_ghz[best_idx]:.3f} GHz<br>{peak_gain[best_idx]:.2f} dBi"],
        textposition="top right",
        textfont=dict(color=ORANGE, size=11)
    ))

    fig2.update_layout(
        title=f"Peak & Mean Gain vs Frequency — {filename}",
        xaxis_title="Frequency (GHz)",
        yaxis_title="Gain (dBi)",
        **LAYOUT_THEME
    )
    fig2.update_xaxes(**AXIS_STYLE)
    fig2.update_yaxes(**AXIS_STYLE)
    launch(fig2, "3d_gain_vs_freq")

    # ── Figure 3: 3D Surface (rotatable!) ─────────────────────
    FG, PA = np.meshgrid(freqs_ghz, phi_plot)
    fig3 = go.Figure()
    fig3.add_trace(go.Surface(
        x=FG, y=PA, z=Z_heat,
        colorscale="Jet",
        opacity=0.92,
        colorbar=dict(
            title="Gain (dBi)",
            tickfont=dict(color=TEXT_COLOR),
            titlefont=dict(color=TEXT_COLOR)
        ),
        hovertemplate=(
            "Freq: %{x:.3f} GHz<br>"
            "Azimuth: %{y:.0f}°<br>"
            "Gain: %{z:.2f} dBi<extra></extra>"
        )
    ))
    fig3.update_layout(
        title=f"3D Gain Surface (rotate with mouse!) — {filename}",
        scene=dict(
            xaxis=dict(title="Frequency (GHz)", gridcolor=GRID_COLOR,
                       backgroundcolor=BG_COLOR, color=TEXT_COLOR),
            yaxis=dict(title="Azimuth (°)",     gridcolor=GRID_COLOR,
                       backgroundcolor=BG_COLOR, color=TEXT_COLOR),
            zaxis=dict(title="Gain (dBi)",      gridcolor=GRID_COLOR,
                       backgroundcolor=BG_COLOR, color=TEXT_COLOR),
            bgcolor=BG_COLOR,
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2))
        ),
        **LAYOUT_THEME
    )
    launch(fig3, "3d_surface")
    return fig1, fig2, fig3


# ─────────────────────────────────────────────────────────────
# PLOT 4: 3D Single Frequency — Polar + Heatmap
# ─────────────────────────────────────────────────────────────

def plot_3d_singlefreq_interactive(phi_azs, elevs, gains, freq_hz, filename=""):
    """
    Two-panel chart for a single-frequency 3D pattern:
    - Left:  Heatmap (Azimuth × Elevation)
    - Right: Polar plot for each elevation cut

    gains shape: (n_phi_az, n_elevs)
    """

    freq_ghz = freq_hz / 1e9

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "xy"}, {"type": "polar"}]],
        subplot_titles=(
            f"Gain Heatmap @ {freq_ghz:.3f} GHz",
            f"Polar Pattern @ {freq_ghz:.3f} GHz"
        )
    )

    # Heatmap
    fig.add_trace(go.Heatmap(
        x=elevs,
        y=phi_azs,
        z=gains,
        colorscale="Jet",
        colorbar=dict(title="Gain (dBi)", tickfont=dict(color=TEXT_COLOR)),
        hovertemplate=(
            "Elev: %{x:.0f}°<br>"
            "Azimuth: %{y:.0f}°<br>"
            "Gain: %{z:.3f} dBi<extra></extra>"
        )
    ), row=1, col=1)

    # Polar for each elevation cut
    ELEV_COLORS = [BLUE, GREEN, ORANGE]
    for ei, (elev, color) in enumerate(zip(elevs, ELEV_COLORS)):
        g = gains[:, ei]
        g_norm = g - g.max()
        fig.add_trace(go.Scatterpolar(
            r=g_norm + 20,
            theta=phi_azs,
            mode="lines",
            name=f"Elev={elev:.0f}°",
            line=dict(color=color, width=2),
            fill="toself",
            fillcolor=f"rgba{tuple(int(color.lstrip('#')[i:i+2],16) for i in (0,2,4)) + (0.06,)}",
            hovertemplate=f"Elev={elev:.0f}°<br>Az: {{theta:.0f}}°<br>Gain: {{r:.1f}} dB<extra></extra>"
        ), row=1, col=2)

    fig.update_layout(
        title=dict(
            text=f"3D Pattern @ {freq_ghz:.4f} GHz — {filename}",
            font=dict(size=16, color=TEXT_COLOR)
        ),
        polar=dict(
            bgcolor=BG_COLOR,
            angularaxis=dict(tickfont=dict(color="#8B949E"),
                             gridcolor=GRID_COLOR, direction="clockwise", rotation=90),
            radialaxis=dict(tickfont=dict(color="#8B949E"), gridcolor=GRID_COLOR)
        ),
        **LAYOUT_THEME
    )
    fig.update_xaxes(title_text="Elevation (°)", **AXIS_STYLE, row=1, col=1)
    fig.update_yaxes(title_text="Azimuth (°)",   **AXIS_STYLE, row=1, col=1)

    launch(fig, "3d_single")
    return fig


# ─────────────────────────────────────────────────────────────
# PLOT 5: Multi-file Overlay — Compare all S11 or Gain files
# ─────────────────────────────────────────────────────────────

def plot_multifile_overlay(records, dtype="S11"):
    """
    Overlays all files of a given type on one interactive chart.
    - Click legend entries to show/hide individual files
    - Hover shows exact value + filename

    This is extremely useful for comparing measurements across
    different antenna designs or test conditions.
    """

    PLOT_COLORS = [BLUE, GREEN, RED, ORANGE, PURPLE, CYAN,
                   "#F0883E", "#56D364", "#FF7B72", "#D2A8FF"]

    filtered = [r for r in records
                if r["dtype"] == dtype and "data" in r and not r.get("error")]

    if not filtered:
        return None

    fig = go.Figure()

    for i, rec in enumerate(filtered):
        df    = rec.get("data_preprocessed", rec["data"])
        color = PLOT_COLORS[i % len(PLOT_COLORS)]
        fname = rec["filename"]

        if dtype == "S11":
            fig.add_trace(go.Scatter(
                x=df["Freq_GHz"], y=df["S11_dB"],
                mode="lines", name=fname,
                line=dict(color=color, width=2),
                hovertemplate=f"{fname}<br>Freq: %{{x:.4f}} GHz<br>S11: %{{y:.2f}} dB<extra></extra>"
            ))
        elif dtype == "Gain":
            fig.add_trace(go.Scatter(
                x=df["Angle_deg"], y=df["Gain_dBi"],
                mode="lines+markers", name=fname,
                line=dict(color=color, width=2),
                marker=dict(size=5),
                hovertemplate=f"{fname}<br>Angle: %{{x:.2f}}°<br>Gain: %{{y:.3f}} dBi<extra></extra>"
            ))

    # Add threshold line for S11
    if dtype == "S11":
        fig.add_hline(y=-10, line_dash="dash", line_color=RED,
                      line_width=1.5,
                      annotation_text="-10 dB threshold",
                      annotation_font_color=RED)
        xlabel, ylabel = "Frequency (GHz)", "S11 (dB)"
        title = f"S11 Comparison — {len(filtered)} files"
    else:
        xlabel, ylabel = "Angle (°)", "Gain (dBi)"
        title = f"Gain Pattern Comparison — {len(filtered)} files"

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=TEXT_COLOR)),
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        **LAYOUT_THEME
    )
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)

    launch(fig, f"multifile_{dtype.lower()}")
    return fig


# ─────────────────────────────────────────────────────────────
# PLOT 6: Frequency Sweep Animation
# ─────────────────────────────────────────────────────────────

def plot_frequency_animation(freqs, elevs, phi_azs, cube, filename=""):
    """
    Animated gain pattern: a slider that sweeps through frequencies.
    - Press Play → watch the radiation pattern morph across frequencies
    - Drag the slider to any frequency manually
    - Each frame = one frequency, showing gain vs azimuth at boresight

    This is the most visually impressive chart — shows how the
    antenna's radiation pattern changes across the frequency band.
    """

    freqs_ghz = freqs / 1e9
    elev0_idx = np.argmin(np.abs(elevs))
    mask      = phi_azs < 360
    phi_plot  = phi_azs[mask]

    # Build one "frame" per frequency
    # Each frame = one Scatter trace of gain vs azimuth
    frames = []
    for fi, fghz in enumerate(freqs_ghz):
        g = cube[mask, elev0_idx, fi]
        frames.append(go.Frame(
            data=[go.Scatter(
                x=phi_plot, y=g,
                mode="lines",
                line=dict(color=BLUE, width=2.5),
                fill="tozeroy",
                fillcolor="rgba(88,166,255,0.12)",
                hovertemplate=f"Az: %{{x:.0f}}°  Gain: %{{y:.2f}} dBi<extra></extra>"
            )],
            name=str(fi),
            layout=go.Layout(title_text=f"Gain Pattern @ {fghz:.3f} GHz — {filename}")
        ))

    # Initial frame (first frequency)
    g0 = cube[mask, elev0_idx, 0]
    fig = go.Figure(
        data=[go.Scatter(
            x=phi_plot, y=g0,
            mode="lines", name="Gain",
            line=dict(color=BLUE, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(88,166,255,0.12)"
        )],
        frames=frames
    )

    # Slider: one step per frequency
    sliders = [dict(
        active=0,
        currentvalue=dict(
            prefix="Frequency: ",
            suffix=" GHz",
            visible=True,
            font=dict(color=TEXT_COLOR, size=13)
        ),
        pad=dict(b=10, t=50),
        steps=[dict(
            method="animate",
            label=f"{fghz:.2f}",
            args=[[str(fi)], dict(
                frame=dict(duration=80, redraw=True),
                mode="immediate",
                transition=dict(duration=40)
            )]
        ) for fi, fghz in enumerate(freqs_ghz)]
    )]

    # Play / Pause buttons
    updatemenus = [dict(
        type="buttons",
        showactive=False,
        y=1.15, x=0,
        buttons=[
            dict(label="▶  Play",
                 method="animate",
                 args=[None, dict(
                     frame=dict(duration=80, redraw=True),
                     fromcurrent=True,
                     transition=dict(duration=40)
                 )]),
            dict(label="⏸  Pause",
                 method="animate",
                 args=[[None], dict(
                     frame=dict(duration=0, redraw=False),
                     mode="immediate",
                     transition=dict(duration=0)
                 )])
        ],
        font=dict(color=TEXT_COLOR)
    )]

    fig.update_layout(
        title=f"Gain Pattern Sweep — {filename}",
        xaxis_title="Azimuth (°)",
        yaxis_title="Gain (dBi)",
        sliders=sliders,
        updatemenus=updatemenus,
        **LAYOUT_THEME
    )
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)

    launch(fig, "animation")
    return fig
