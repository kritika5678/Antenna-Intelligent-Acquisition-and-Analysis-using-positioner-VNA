"""
RF Intelligence Platform — ML Engine
======================================
Exact implementation from the 4 provided notebooks:
  s11_final_ml.ipynb  → run_s11_ml()
  gain_ml.ipynb       → run_gain_ml()
  s21_ml.ipynb        → run_s21_ml()
  3d_ml.ipynb         → run_3d_ml()

Each function:
  1. Accepts data already loaded (no hardcoded file paths)
  2. Trains the model exactly as in the notebook
  3. Returns results dict + matplotlib Figure ready to embed in GUI
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from core.radiation import surface_from_1d_pattern


# ── Shared dark-compatible plot style ─────────────────────────
PLT_STYLE = {
    "figure.facecolor":  "#161B22",
    "axes.facecolor":    "#0D1117",
    "axes.edgecolor":    "#30363D",
    "axes.labelcolor":   "#C9D1D9",
    "axes.titlecolor":   "#E6EDF3",
    "axes.grid":         True,
    "grid.color":        "#21262D",
    "grid.linestyle":    "--",
    "grid.alpha":        0.6,
    "xtick.color":       "#8B949E",
    "ytick.color":       "#8B949E",
    "text.color":        "#C9D1D9",
    "legend.facecolor":  "#161B22",
    "legend.edgecolor":  "#30363D",
    "legend.labelcolor": "#C9D1D9",
}


def _safe_r2(y_true, y_pred):
    """Return R2 when it is meaningful, otherwise 0 for tiny test splits."""
    if len(y_true) < 2:
        return 0.0
    return float(r2_score(y_true, y_pred))


def _vswr_from_s11(s11_db):
    s11_safe = np.clip(s11_db, a_min=-np.inf, a_max=-0.001)
    gamma = np.minimum(np.abs(10 ** (s11_safe / 20.0)), 0.9999)
    return (1 + gamma) / (1 - gamma)


def _style_3d_axis(ax, title):
    ax.set_title(title, fontweight="bold", pad=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=24, azim=42)
    ax.set_box_aspect((1, 1, 0.75))
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.tick_params(colors="#8B949E")


def _plot_3d_surface(ax, angle_deg, gain_db, title):
    x, y, z, radius = surface_from_1d_pattern(angle_deg, gain_db)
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
    _style_3d_axis(ax, title)
    return surf


def query_s11_manual(df, target_freq, include_fig=True):
    """Train on an uploaded S11 sweep and estimate S11/VSWR at a new frequency."""
    try:
        freqs_raw_ghz = df["Freq_GHz"].values
        s11_raw_db = df["S11_dB"].values
        target_freq = float(target_freq)

        valid_mask = s11_raw_db <= 0
        freqs_clean = freqs_raw_ghz[valid_mask].reshape(-1, 1)
        s11_clean = s11_raw_db[valid_mask]
        if len(freqs_clean) < 5:
            return {"error": "Not enough valid S11 data points (need S11 <= 0 dB)."}

        X_train, X_test, y_train, y_test = train_test_split(
            freqs_clean, s11_clean, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        r2 = _safe_r2(y_test, model.predict(X_test))

        pred_s11 = float(model.predict(np.array([[target_freq]]))[0])
        pred_s11 = min(pred_s11, -0.001)
        pred_vswr = float(_vswr_from_s11(np.array([pred_s11]))[0])
        is_extrap = target_freq < freqs_clean.min() or target_freq > freqs_clean.max()

        fig = None
        if include_fig:
            freqs_high = np.linspace(freqs_clean.min(), freqs_clean.max(), 1000)
            s11_high = np.minimum(
                model.predict(freqs_high.reshape(-1, 1)), -0.001)
            vswr_high = _vswr_from_s11(s11_high)
            with plt.rc_context(PLT_STYLE):
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
                ax1.plot(freqs_clean.ravel(), s11_clean, "o",
                         color="#484F58", markersize=4, label="Uploaded data")
                ax1.plot(freqs_high, s11_high, color="#58A6FF",
                         linewidth=2.2, label="ML prediction")
                ax1.scatter([target_freq], [pred_s11], marker="*",
                            s=180, color="#D29922", zorder=5,
                            label=f"Query: {pred_s11:.2f} dB")
                ax1.axhline(-10, color="#F85149", linestyle="--",
                            linewidth=1.2, label="-10 dB")
                ax1.set_title("Manual Frequency Query: S11")
                ax1.set_xlabel("Frequency (GHz)")
                ax1.set_ylabel("S11 (dB)")
                ax1.legend(fontsize=8)

                ax2.plot(freqs_high, vswr_high, color="#F85149",
                         linewidth=2.2, label="Predicted VSWR")
                ax2.scatter([target_freq], [pred_vswr], marker="*",
                            s=180, color="#D29922", zorder=5,
                            label=f"Query: {pred_vswr:.2f}:1")
                ax2.axhline(2.0, color="#3FB950", linestyle="--",
                            linewidth=1.2, label="VSWR = 2")
                ax2.set_title("VSWR at New Frequency")
                ax2.set_xlabel("Frequency (GHz)")
                ax2.set_ylabel("VSWR")
                ax2.set_ylim(1, max(5, min(20, float(np.nanmax(vswr_high)) + 1)))
                ax2.legend(fontsize=8)
                plt.tight_layout()

        return {
            "model": model,
            "r2": round(r2, 4),
            "target_freq": round(target_freq, 4),
            "predicted_s11": round(pred_s11, 3),
            "predicted_vswr": round(pred_vswr, 4),
            "is_extrapolated": bool(is_extrap),
            "freq_min": round(float(freqs_clean.min()), 4),
            "freq_max": round(float(freqs_clean.max()), 4),
            "fig": fig,
            "error": None,
        }
    except Exception as e:
        return {"error": str(e), "fig": None}


def query_gain_manual(df, target_angle, include_fig=True):
    """Train on an uploaded gain cut and estimate gain at a new angle."""
    try:
        angles_raw = df["Angle_deg"].values.reshape(-1, 1)
        gain_raw = df["Gain_dBi"].values
        target_angle = float(target_angle)
        if len(angles_raw) < 4:
            return {"error": "Not enough gain data points (need >= 4)."}

        scaler = StandardScaler()
        angles_scaled = scaler.fit_transform(angles_raw)
        X_train, X_test, y_train, y_test = train_test_split(
            angles_scaled, gain_raw, test_size=0.2, random_state=42)
        model = SVR(kernel="rbf", C=100, gamma=0.1)
        model.fit(X_train, y_train)
        r2 = _safe_r2(y_test, model.predict(X_test))

        query_scaled = scaler.transform(np.array([[target_angle]]))
        pred_gain = float(model.predict(query_scaled)[0])
        is_extrap = target_angle < angles_raw.min() or target_angle > angles_raw.max()

        pattern_angles = np.linspace(0, 360, 361)
        pattern_gain = model.predict(scaler.transform(pattern_angles.reshape(-1, 1)))
        dense_angles = np.linspace(angles_raw.min(), angles_raw.max(), 2000)
        dense_gain = model.predict(scaler.transform(dense_angles.reshape(-1, 1)))
        peak_idx = int(np.argmax(dense_gain))
        peak_gain = float(dense_gain[peak_idx])
        peak_angle = float(dense_angles[peak_idx])

        fig = None
        if include_fig:
            with plt.rc_context(PLT_STYLE):
                fig = plt.figure(figsize=(16, 5.5))
                ax1 = fig.add_subplot(1, 3, 1)
                ax1.plot(angles_raw.ravel(), gain_raw, "o",
                         color="#484F58", markersize=5, label="Uploaded data")
                ax1.plot(dense_angles, dense_gain, color="#F85149",
                         linewidth=2.4, label="SVR interpolation")
                ax1.scatter([target_angle], [pred_gain], marker="*",
                            s=180, color="#D29922", zorder=5,
                            label=f"Query: {pred_gain:.2f} dBi")
                ax1.scatter([peak_angle], [peak_gain], marker="^",
                            s=90, color="#58A6FF", zorder=4,
                            label=f"Peak: {peak_gain:.2f} dBi")
                ax1.set_title("Manual Angle Query: Gain")
                ax1.set_xlabel("Angle (degrees)")
                ax1.set_ylabel("Gain (dBi)")
                ax1.legend(fontsize=8)

                ax2 = fig.add_subplot(1, 3, 2, projection="polar")
                norm_pattern = pattern_gain - np.max(pattern_gain)
                ax2.plot(np.radians(pattern_angles), norm_pattern + 30,
                         color="#58A6FF", linewidth=2.2)
                ax2.scatter([np.radians(target_angle % 360)],
                            [pred_gain - np.max(pattern_gain) + 30],
                            marker="*", s=160, color="#D29922", zorder=5)
                ax2.set_title("Radiation Pattern", pad=16)
                ax2.set_theta_zero_location("N")
                ax2.set_theta_direction(-1)
                ax2.patch.set_facecolor("#0D1117")

                ax3 = fig.add_subplot(1, 3, 3, projection="3d")
                _plot_3d_surface(
                    ax3, pattern_angles, pattern_gain,
                    "Approx. 3D Radiation Surface")
                plt.tight_layout()

        return {
            "model": model,
            "scaler": scaler,
            "r2": round(r2, 4),
            "target_angle": round(target_angle, 3),
            "predicted_gain": round(pred_gain, 3),
            "peak_gain": round(peak_gain, 3),
            "peak_angle": round(peak_angle, 3),
            "avg_gain": round(float(gain_raw.mean()), 3),
            "gain_range": round(float(gain_raw.max() - gain_raw.min()), 3),
            "is_extrapolated": bool(is_extrap),
            "angle_min": round(float(angles_raw.min()), 3),
            "angle_max": round(float(angles_raw.max()), 3),
            "pattern_angles": pattern_angles,
            "pattern_gain": pattern_gain,
            "fig": fig,
            "error": None,
        }
    except Exception as e:
        return {"error": str(e), "fig": None}


def query_3d_manual(freqs_ghz, angles_deg, matrix_3d, target_freq,
                    target_angle, include_fig=True):
    """Estimate radiation magnitude at a new frequency-angle pair."""
    try:
        freqs_ghz = np.asarray(freqs_ghz, dtype=float)
        angles_deg = np.asarray(angles_deg, dtype=float)
        matrix_3d = np.asarray(matrix_3d, dtype=float)
        target_freq = float(target_freq)
        target_angle = float(target_angle)

        X, y = [], []
        for angle_idx, angle in enumerate(angles_deg):
            for freq_idx, freq in enumerate(freqs_ghz):
                X.append([freq, angle])
                y.append(matrix_3d[angle_idx, freq_idx])
        X = np.array(X)
        y = np.array(y)
        if len(X) < 10:
            return {"error": "Not enough 3D data."}

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        r2 = _safe_r2(y_test, model.predict(X_test))

        pred_mag = float(model.predict([[target_freq, target_angle]])[0])
        pattern_angles = np.linspace(0, 360, 361)
        pattern_magnitude = model.predict(
            np.column_stack([
                np.full_like(pattern_angles, target_freq, dtype=float),
                pattern_angles,
            ]))
        line_magnitude = model.predict(
            np.column_stack([
                freqs_ghz,
                np.full_like(freqs_ghz, target_angle, dtype=float),
            ]))
        peak_idx = int(np.argmax(pattern_magnitude))
        is_extrap = (
            target_freq < freqs_ghz.min()
            or target_freq > freqs_ghz.max()
            or target_angle < angles_deg.min()
            or target_angle > angles_deg.max()
        )

        fig = None
        if include_fig:
            with plt.rc_context(PLT_STYLE):
                fig = plt.figure(figsize=(17, 5.5))
                ax1 = fig.add_subplot(1, 3, 1)
                ax1.plot(freqs_ghz, line_magnitude, color="#3FB950",
                         linewidth=2.2, label="ML at query angle")
                ax1.scatter([target_freq], [pred_mag], marker="*",
                            s=180, color="#D29922", zorder=5,
                            label=f"Query: {pred_mag:.2f} dB")
                ax1.set_title("Magnitude vs Frequency")
                ax1.set_xlabel("Frequency (GHz)")
                ax1.set_ylabel("Magnitude (dB)")
                ax1.legend(fontsize=8)

                ax2 = fig.add_subplot(1, 3, 2, projection="polar")
                norm_pattern = pattern_magnitude - np.max(pattern_magnitude)
                ax2.plot(np.radians(pattern_angles), norm_pattern + 30,
                         color="#58A6FF", linewidth=2.2)
                ax2.scatter([np.radians(target_angle % 360)],
                            [pred_mag - np.max(pattern_magnitude) + 30],
                            marker="*", s=160, color="#D29922", zorder=5)
                ax2.set_title("Radiation Pattern", pad=16)
                ax2.set_theta_zero_location("N")
                ax2.set_theta_direction(-1)
                ax2.patch.set_facecolor("#0D1117")

                ax3 = fig.add_subplot(1, 3, 3, projection="3d")
                surf = _plot_3d_surface(
                    ax3, pattern_angles, pattern_magnitude,
                    "3D Radiation Surface")
                fig.colorbar(surf, ax=ax3, shrink=0.58, pad=0.08)
                plt.tight_layout()

        return {
            "model": model,
            "r2": round(r2, 4),
            "target_freq": round(target_freq, 4),
            "target_angle": round(target_angle, 3),
            "predicted_magnitude": round(pred_mag, 3),
            "pattern_peak": round(float(np.max(pattern_magnitude)), 3),
            "pattern_peak_angle": round(float(pattern_angles[peak_idx]), 3),
            "is_extrapolated": bool(is_extrap),
            "freq_min": round(float(freqs_ghz.min()), 4),
            "freq_max": round(float(freqs_ghz.max()), 4),
            "angle_min": round(float(angles_deg.min()), 3),
            "angle_max": round(float(angles_deg.max()), 3),
            "pattern_angles": pattern_angles,
            "pattern_magnitude": pattern_magnitude,
            "fig": fig,
            "error": None,
        }
    except Exception as e:
        return {"error": str(e), "fig": None}


# ─────────────────────────────────────────────────────────────
# MODEL 1: S11 ML  (from s11_final_ml.ipynb)
# Algorithm: Random Forest Regressor
# Input:     Frequency (GHz) → S11 (dB)
# ─────────────────────────────────────────────────────────────

def run_s11_ml(df):
    """
    Exact replication of s11_final_ml.ipynb.

    Notebook logic:
      1. Load CSV, get freqs_raw_ghz and s11_raw_db
      2. Filter out physically impossible S11 > 0 dB
      3. Train RandomForestRegressor(n_estimators=100)
      4. Predict on 5000-point high-res frequency grid
      5. Compute VSWR from predicted S11
      6. Find resonant frequency, min S11, min VSWR, bandwidth
      7. Plot: top=S11, bottom=VSWR, both raw+predicted

    Parameters
    ----------
    df : DataFrame with columns [Freq_GHz, S11_dB]
         (already loaded by engine.py)

    Returns
    -------
    dict with keys:
      model, r2, res_freq, min_s11, min_vswr,
      bw_ghz, f_low, f_high, fig, error
    """
    try:
        freqs_raw_ghz = df["Freq_GHz"].values
        s11_raw_db    = df["S11_dB"].values

        # ── Step 1: Filter impossible values (S11 > 0) ───────
        valid_mask  = s11_raw_db <= 0
        freqs_clean = freqs_raw_ghz[valid_mask].reshape(-1, 1)
        s11_clean   = s11_raw_db[valid_mask]
        invalid_count = len(s11_raw_db) - len(s11_clean)

        if len(freqs_clean) < 5:
            return {"error": "Not enough valid S11 data points (need S11 ≤ 0 dB)."}

        # ── Step 2: Train RF model ────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            freqs_clean, s11_clean, test_size=0.2, random_state=42)

        s11_model = RandomForestRegressor(n_estimators=100, random_state=42)
        s11_model.fit(X_train, y_train)

        # ── Step 3: R2 score ──────────────────────────────────
        y_pred_test = s11_model.predict(X_test)
        r2          = r2_score(y_test, y_pred_test)

        # ── Step 4: High-res prediction (5000 pts) ────────────
        freqs_high_res    = np.linspace(
            freqs_clean.min(), freqs_clean.max(), 5000).reshape(-1, 1)
        s11_ml_predicted  = s11_model.predict(freqs_high_res)
        s11_ml_predicted  = np.clip(s11_ml_predicted, a_min=-np.inf, a_max=-0.001)

        # ── Step 5: VSWR from predicted S11 ──────────────────
        gamma_ml          = 10 ** (s11_ml_predicted / 20.0)
        vswr_ml_predicted = (1 + gamma_ml) / (1 - gamma_ml)

        s11_clean_safe = np.clip(s11_clean, a_min=-np.inf, a_max=-0.001)
        gamma_raw      = 10 ** (s11_clean_safe / 20.0)
        vswr_raw       = (1 + gamma_raw) / (1 - gamma_raw)

        # ── Step 6: Key parameters ────────────────────────────
        res_idx  = np.argmin(s11_ml_predicted)
        res_freq = freqs_high_res[res_idx][0]
        min_s11  = s11_ml_predicted[res_idx]
        min_vswr = vswr_ml_predicted[res_idx]

        below_10db = np.where(s11_ml_predicted <= -10.0)[0]
        if len(below_10db) > 0:
            f_low  = freqs_high_res[below_10db[0]][0]
            f_high = freqs_high_res[below_10db[-1]][0]
            bw_ghz = f_high - f_low
        else:
            f_low = f_high = bw_ghz = 0.0

        # ── Step 7: Plot (exact notebook layout) ─────────────
        with plt.rc_context(PLT_STYLE):
            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(12, 9), sharex=True)

            # Top: S11
            ax1.plot(freqs_clean, s11_clean,
                     'o', color='#484F58', markersize=4,
                     label='Raw VNA Data', zorder=2)
            ax1.plot(freqs_high_res.ravel(), s11_ml_predicted,
                     '-', color='#58A6FF', linewidth=2.5,
                     label='ML S11 Prediction', zorder=3)
            ax1.axhline(-10, color='#F85149', linestyle='--',
                        linewidth=1.5, label='-10 dB Threshold')
            ax1.plot(res_freq, min_s11, '*',
                     color='#D29922', markersize=14,
                     label=f'Resonance: {res_freq:.3f} GHz', zorder=4)
            if bw_ghz > 0:
                ax1.axvspan(f_low, f_high, alpha=0.10,
                            color='#3FB950', label=f'BW: {bw_ghz*1000:.0f} MHz')
            ax1.set_title(
                'Antenna Impedance Match: ML Predicted S11 & VSWR',
                fontsize=13, fontweight='bold', pad=12)
            ax1.set_ylabel('S11 Magnitude (dB)', fontweight='bold')
            ax1.legend(loc='upper right', fontsize=9)

            # Bottom: VSWR
            ax2.plot(freqs_clean, vswr_raw,
                     'o', color='#484F58', markersize=4,
                     label='Raw VSWR Data')
            ax2.plot(freqs_high_res.ravel(), vswr_ml_predicted,
                     '-', color='#F85149', linewidth=2.5,
                     label='ML VSWR Prediction')
            ax2.axhline(2.0, color='#3FB950', linestyle='-.',
                        linewidth=1.5, label='VSWR < 2.0 Limit')
            ax2.plot(res_freq, min_vswr, '*',
                     color='#D29922', markersize=14)
            ax2.set_ylim(1, 10)
            ax2.set_xlabel('Frequency (GHz)', fontweight='bold')
            ax2.set_ylabel('VSWR', fontweight='bold')
            ax2.legend(loc='upper right', fontsize=9)

            bw_str = f"{bw_ghz*1000:.0f} MHz ({f_low:.3f}–{f_high:.3f} GHz)" \
                     if bw_ghz > 0 else "None (S11 never ≤ -10 dB)"
            metrics = (f"R² Score:    {r2:.4f}\n"
                       f"Resonance:   {res_freq:.4f} GHz\n"
                       f"Min S11:     {min_s11:.2f} dB\n"
                       f"Min VSWR:    {min_vswr:.3f}:1\n"
                       f"Bandwidth:   {bw_str}\n"
                       f"Filtered:    {invalid_count} bad pts")
            fig.text(0.01, 0.01, metrics, fontsize=9,
                     bbox=dict(facecolor='#161B22', alpha=0.9,
                               edgecolor='#30363D', boxstyle='round,pad=0.5'),
                     verticalalignment='bottom', color='#C9D1D9')

            plt.tight_layout(rect=[0, 0.13, 1, 1])

        return {
            "model":    s11_model,
            "r2":       round(r2, 4),
            "res_freq": round(res_freq, 4),
            "min_s11":  round(min_s11, 3),
            "min_vswr": round(min_vswr, 4),
            "bw_ghz":   round(bw_ghz, 4),
            "bw_mhz":   round(bw_ghz * 1000, 1),
            "f_low":    round(f_low, 4),
            "f_high":   round(f_high, 4),
            "n_valid":  int(len(freqs_clean)),
            "n_filtered": int(invalid_count),
            "fig":      fig,
            "error":    None,
        }

    except Exception as e:
        return {"error": str(e), "fig": None}


# ─────────────────────────────────────────────────────────────
# MODEL 2: GAIN ML  (from gain_ml.ipynb)
# Algorithm: SVR (RBF kernel) with StandardScaler
# Input:     Angle (deg) → Gain (dBi)
# ─────────────────────────────────────────────────────────────

def run_gain_ml(df):
    """
    Exact replication of gain_ml.ipynb.

    Notebook logic:
      1. Load CSV, angles as X, gain as y
      2. StandardScaler on X
      3. Train SVR(kernel='rbf', C=100, gamma=0.1)
      4. Predict on 2000-point high-res angle grid
      5. Find peak gain and its angle
      6. Plot: raw + ML prediction + peak marker

    Parameters
    ----------
    df : DataFrame with columns [Angle_deg, Gain_dBi]
    """
    try:
        angles_raw = df["Angle_deg"].values.reshape(-1, 1)
        gain_raw   = df["Gain_dBi"].values

        if len(angles_raw) < 4:
            return {"error": "Not enough gain data points (need ≥ 4)."}

        # ── Step 1: Scale ─────────────────────────────────────
        scaler_X     = StandardScaler()
        angles_scaled = scaler_X.fit_transform(angles_raw)

        # ── Step 2: Train SVR ─────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            angles_scaled, gain_raw, test_size=0.2, random_state=42)

        gain_model = SVR(kernel='rbf', C=100, gamma=0.1)
        gain_model.fit(X_train, y_train)

        # ── Step 3: R2 ───────────────────────────────────────
        r2 = r2_score(y_test, gain_model.predict(X_test))

        # ── Step 4: High-res prediction (2000 pts) ────────────
        a_min = angles_raw.min()
        a_max = angles_raw.max()
        angles_high_res        = np.linspace(a_min, a_max, 2000).reshape(-1, 1)
        angles_high_res_scaled = scaler_X.transform(angles_high_res)
        gain_ml_predicted      = gain_model.predict(angles_high_res_scaled)

        # ── Step 5: Peak ──────────────────────────────────────
        peak_idx       = np.argmax(gain_ml_predicted)
        true_peak_angle = angles_high_res[peak_idx][0]
        true_peak_gain  = gain_ml_predicted[peak_idx]

        # ── Step 6: Plot ──────────────────────────────────────
        with plt.rc_context(PLT_STYLE):
            fig = plt.figure(figsize=(16, 6))
            ax = fig.add_subplot(1, 3, 1)

            ax.plot(angles_raw.ravel(), gain_raw,
                    'o', color='#484F58', markersize=7,
                    label='Raw VNA Measurements', zorder=2)
            ax.plot(angles_high_res.ravel(), gain_ml_predicted,
                    '-', color='#F85149', linewidth=2.5,
                    label='ML High-Res Interpolation (SVR)', zorder=3)
            ax.plot(true_peak_angle, true_peak_gain,
                    '*', color='#58A6FF', markersize=14,
                    label=f'ML Peak: {true_peak_gain:.2f} dBi @ {true_peak_angle:.2f}°',
                    zorder=4)

            ax.set_title('1D Gain Pattern: SVR ML Interpolation',
                         fontsize=13, fontweight='bold', pad=12)
            ax.set_xlabel('Angle (degrees)', fontweight='bold')
            ax.set_ylabel('Gain (dBi)', fontweight='bold')
            ax.legend(fontsize=10)

            ax_polar = fig.add_subplot(1, 3, 2, projection='polar')
            polar_angles = np.linspace(0, 360, 361)
            polar_gain = gain_model.predict(
                scaler_X.transform(polar_angles.reshape(-1, 1)))
            polar_norm = polar_gain - np.max(polar_gain)
            ax_polar.plot(np.radians(polar_angles), polar_norm + 30,
                          color='#58A6FF', linewidth=2.3)
            ax_polar.scatter([np.radians(true_peak_angle % 360)],
                             [true_peak_gain - np.max(polar_gain) + 30],
                             marker='*', s=150, color='#D29922', zorder=5)
            ax_polar.set_title('Radiation Pattern (Polar)',
                               fontsize=13, fontweight='bold', pad=16)
            ax_polar.set_theta_zero_location('N')
            ax_polar.set_theta_direction(-1)
            ax_polar.patch.set_facecolor('#0D1117')

            ax_surface = fig.add_subplot(1, 3, 3, projection='3d')
            _plot_3d_surface(
                ax_surface, polar_angles, polar_gain,
                'Approx. 3D Radiation Surface')

            metrics = (f"R² Score:    {r2:.4f}\n"
                       f"Peak Gain:   {true_peak_gain:.3f} dBi\n"
                       f"Peak Angle:  {true_peak_angle:.3f}°\n"
                       f"Avg Gain:    {gain_raw.mean():.3f} dBi\n"
                       f"Algorithm:   SVR (RBF, C=100)")
            fig.text(0.01, 0.01, metrics, fontsize=9,
                     bbox=dict(facecolor='#161B22', alpha=0.9,
                               edgecolor='#30363D', boxstyle='round,pad=0.5'),
                     verticalalignment='bottom', color='#C9D1D9')

            plt.tight_layout(rect=[0, 0.13, 1, 1])

        return {
            "model":           gain_model,
            "scaler":          scaler_X,
            "r2":              round(r2, 4),
            "peak_angle":      round(true_peak_angle, 3),
            "peak_gain":       round(true_peak_gain, 3),
            "avg_gain":        round(float(gain_raw.mean()), 3),
            "gain_range":      round(float(gain_raw.max() - gain_raw.min()), 3),
            "fig":             fig,
            "error":           None,
        }

    except Exception as e:
        return {"error": str(e), "fig": None}


# ─────────────────────────────────────────────────────────────
# MODEL 3: S21 ML  (from s21_ml.ipynb)
# Algorithm: Random Forest Regressor
# Input:     [Frequency, Angle] → S21 (dB)
# ─────────────────────────────────────────────────────────────

def run_s21_ml(freqs_ghz, angles_deg, s21_matrix, target_angle=0.0, target_freq=None):
    """
    Exact replication of s21_ml.ipynb.

    Notebook logic:
      1. Build feature matrix X=[freq, angle], y=S21
      2. Train RandomForestRegressor(n_estimators=100)
      3. Predict S21 at target_angle across all frequencies
      4. Predict polar pattern at target_freq
      5. Plot: line plot (S21 vs freq) + polar pattern

    Parameters
    ----------
    freqs_ghz  : 1D array of frequencies
    angles_deg : 1D array of azimuth angles
    s21_matrix : 2D array shape (n_freqs, n_angles)
    target_angle : float, azimuth for line plot (default 0°)
    target_freq  : float GHz for polar plot (default = freq at peak S21)
    """
    try:
        # ── Step 1: Build feature matrix ─────────────────────
        X, y = [], []
        for i, f in enumerate(freqs_ghz):
            for j, a in enumerate(angles_deg):
                X.append([f, a])
                y.append(s21_matrix[i, j])
        X = np.array(X)
        y = np.array(y)

        if len(X) < 10:
            return {"error": "Not enough S21 data points."}

        # ── Step 2: Train ─────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)
        s21_model = RandomForestRegressor(n_estimators=100, random_state=42)
        s21_model.fit(X_train, y_train)

        # ── Step 3: R2 ───────────────────────────────────────
        r2 = r2_score(y_test, s21_model.predict(X_test))

        # ── Step 4: Predict at target_angle (line plot) ──────
        angle_idx         = np.argmin(np.abs(angles_deg - target_angle))
        actual_angle      = angles_deg[angle_idx]
        s21_at_angle      = s21_matrix[:, angle_idx]

        X_line = np.array([[f, actual_angle] for f in freqs_ghz])
        s21_ml_line = s21_model.predict(X_line)

        # ── Step 5: Polar pattern at target_freq ─────────────
        if target_freq is None:
            peak_idx    = np.unravel_index(np.argmax(s21_matrix), s21_matrix.shape)
            target_freq = freqs_ghz[peak_idx[0]]

        is_extrap   = target_freq < freqs_ghz.min() or target_freq > freqs_ghz.max()
        freq_idx    = np.argmin(np.abs(freqs_ghz - target_freq))
        actual_freq = freqs_ghz[freq_idx]
        raw_s21_polar = s21_matrix[freq_idx, :]

        high_res_angles     = np.linspace(0, 360, 361)
        high_res_angles_rad = np.radians(high_res_angles)
        X_polar             = np.array([[target_freq, a] for a in high_res_angles])
        ml_polar            = s21_model.predict(X_polar)
        target_s21          = float(
            s21_model.predict(np.array([[target_freq, actual_angle]]))[0])

        # ── Step 6: Plot (2 panels: line + polar) ────────────
        with plt.rc_context(PLT_STYLE):
            fig = plt.figure(figsize=(14, 7))

            # Left: S21 vs Frequency at target angle
            ax1 = fig.add_subplot(1, 2, 1)
            ax1.plot(freqs_ghz, s21_at_angle,
                     color='#3FB950', linewidth=4, alpha=0.35,
                     label=f'Raw S21 @ {actual_angle:.0f}°')
            ax1.plot(freqs_ghz, s21_ml_line,
                     color='#3FB950', linewidth=2, linestyle='--',
                     label=f'ML Predicted S21 @ {actual_angle:.0f}°')
            ax1.scatter([target_freq], [target_s21],
                        marker='*', s=170, color='#D29922', zorder=5,
                        label=f'Query: {target_s21:.2f} dB')
            ax1.set_title('S21 vs Frequency: Raw vs ML',
                          fontsize=12, fontweight='bold', pad=10)
            ax1.set_xlabel('Frequency (GHz)', fontweight='bold')
            ax1.set_ylabel('S21 Magnitude (dB)', fontweight='bold')
            ax1.legend(fontsize=9, loc='lower right')

            # Right: Polar pattern at target_freq
            raw_angles_rad = np.radians(angles_deg)
            ax2 = fig.add_subplot(1, 2, 2, projection='polar')
            ax2.plot(raw_angles_rad, raw_s21_polar,
                     'o', color='#F85149', markersize=5, alpha=0.6,
                     label='Raw VNA Data')
            ax2.plot(high_res_angles_rad, ml_polar,
                     '-', color='#3FB950', linewidth=2.5,
                     label='ML High-Res (1° steps)')
            ax2.set_theta_zero_location('N')
            ax2.set_theta_direction(-1)
            r_min = float(np.min(raw_s21_polar)) - 5
            ax2.set_rmin(r_min)
            ttl = f'{"EXTRAPOLATED " if is_extrap else ""}Pattern @ {target_freq:.3f} GHz'
            ax2.set_title(ttl, fontsize=11, fontweight='bold', pad=18,
                          color='#F85149' if is_extrap else '#E6EDF3')
            ax2.legend(loc='lower right',
                       bbox_to_anchor=(1.15, -0.1), fontsize=8)
            ax2.tick_params(colors='#8B949E')

            fig.suptitle('S21 Transmission ML Analysis',
                         fontsize=14, fontweight='bold')

            metrics = (f"R² Score:      {r2:.4f}\n"
                       f"Target Angle:  {actual_angle:.0f}°\n"
                       f"Target Freq:   {target_freq:.3f} GHz\n"
                       f"Target S21:    {target_s21:.2f} dB\n"
                       f"Peak S21:      {float(np.max(s21_matrix)):.2f} dB\n"
                       f"Algorithm:     Random Forest")
            fig.text(0.01, 0.01, metrics, fontsize=8,
                     bbox=dict(facecolor='#161B22', alpha=0.9,
                               edgecolor='#30363D', boxstyle='round,pad=0.5'),
                     verticalalignment='bottom', color='#C9D1D9')

            plt.tight_layout(rect=[0, 0.10, 1, 0.97])

        return {
            "model":        s21_model,
            "r2":           round(r2, 4),
            "target_angle": actual_angle,
            "target_freq":  target_freq,
            "target_s21":   round(target_s21, 3),
            "peak_s21":     round(float(np.max(s21_matrix)), 3),
            "fig":          fig,
            "error":        None,
        }

    except Exception as e:
        return {"error": str(e), "fig": None}


# ─────────────────────────────────────────────────────────────
# MODEL 4: 3D ML  (from 3d_ml.ipynb)
# Algorithm: Random Forest Regressor
# Input:     [Frequency, Angle] → Radiation Magnitude
# ─────────────────────────────────────────────────────────────

def run_3d_ml(freqs_ghz, angles_deg, matrix_3d):
    """
    Exact replication of 3d_ml.ipynb.

    Notebook logic:
      1. Flatten matrix into X=[freq, angle], y=magnitude
      2. Train RandomForestRegressor(n_estimators=100)
      3. Create 100×180 high-res mesh and predict
      4. Plot: 3D surface + actual-vs-predicted scatter

    Parameters
    ----------
    freqs_ghz  : 1D array of frequencies in GHz
    angles_deg : 1D array of azimuth angles in degrees
    matrix_3d  : 2D array shape (n_angles, n_freqs)  ← note: angles first
    """
    try:
        # ── Step 1: Build feature matrix ─────────────────────
        X, y = [], []
        for angle_idx, a in enumerate(angles_deg):
            for freq_idx, f in enumerate(freqs_ghz):
                X.append([f, a])
                y.append(matrix_3d[angle_idx, freq_idx])
        X = np.array(X)
        y = np.array(y)

        if len(X) < 10:
            return {"error": "Not enough 3D data."}

        # ── Step 2: Train ─────────────────────────────────────
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)
        model_3d = RandomForestRegressor(n_estimators=100, random_state=42)
        model_3d.fit(X_train, y_train)

        # ── Step 3: R2 ───────────────────────────────────────
        y_pred_test = model_3d.predict(X_test)
        r2          = r2_score(y_test, y_pred_test)

        # ── Step 4: High-res mesh (100×180) ──────────────────
        f_highres = np.linspace(freqs_ghz.min(), freqs_ghz.max(), 100)
        a_highres = np.linspace(angles_deg.min(), angles_deg.max(), 180)
        Angles_Grid, Freqs_Grid = np.meshgrid(a_highres, f_highres)

        mesh_features = np.column_stack(
            (Freqs_Grid.ravel(), Angles_Grid.ravel()))
        S21_Predicted = model_3d.predict(mesh_features)
        S21_Grid      = S21_Predicted.reshape(Freqs_Grid.shape)

        # ── Step 5: Plot (3D surface + scatter) ──────────────
        with plt.rc_context(PLT_STYLE):
            fig = plt.figure(figsize=(16, 7))

            # Left: 3D surface
            ax1 = fig.add_subplot(1, 2, 1, projection='3d')
            surf = ax1.plot_surface(
                Angles_Grid, Freqs_Grid, S21_Grid,
                cmap='plasma', edgecolor='none', alpha=0.9, antialiased=True)
            ax1.set_title('3D ML Interpolated Radiation Landscape',
                          fontweight='bold', pad=18, fontsize=12)
            ax1.set_xlabel('\nAngle (Degrees)', fontweight='bold')
            ax1.set_ylabel('\nFrequency (GHz)', fontweight='bold')
            ax1.set_zlabel('\nMagnitude (dB)', fontweight='bold')
            ax1.view_init(elev=35, azim=45)
            ax1.tick_params(colors='#8B949E')
            ax1.xaxis.pane.fill = False
            ax1.yaxis.pane.fill = False
            ax1.zaxis.pane.fill = False
            cbar = fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=10, pad=0.1)
            cbar.set_label('Radiation Magnitude (dB)',
                           fontweight='bold', color='#C9D1D9')
            cbar.ax.yaxis.set_tick_params(color='#C9D1D9')
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#C9D1D9')

            # Right: Actual vs Predicted scatter
            ax2 = fig.add_subplot(1, 2, 2)
            ax2.scatter(y_test, y_pred_test,
                        alpha=0.55, color='#3FB950',
                        edgecolors='#21262D', linewidth=0.4, s=25,
                        label='Test Predictions')
            mn = min(np.min(y_test), np.min(y_pred_test))
            mx = max(np.max(y_test), np.max(y_pred_test))
            ax2.plot([mn, mx], [mn, mx], 'r--', linewidth=2,
                     label='Perfect Fit')
            ax2.set_title(
                f'Model Validation: Actual vs Predicted\nR² = {r2:.4f}',
                fontweight='bold', fontsize=12, pad=10)
            ax2.set_xlabel('Actual Magnitude (dB)', fontweight='bold')
            ax2.set_ylabel('ML Predicted Magnitude (dB)', fontweight='bold')
            ax2.legend(fontsize=10)

            fig.suptitle('3D Spatial ML Analysis — Random Forest',
                         fontweight='bold', fontsize=14)

            metrics = (f"R² Score:    {r2:.4f}\n"
                       f"Train pts:   {len(X_train)}\n"
                       f"Test pts:    {len(X_test)}\n"
                       f"Freq range:  {freqs_ghz.min():.2f}–{freqs_ghz.max():.2f} GHz\n"
                       f"Angle range: {angles_deg.min():.0f}°–{angles_deg.max():.0f}°")
            fig.text(0.01, 0.01, metrics, fontsize=8,
                     bbox=dict(facecolor='#161B22', alpha=0.9,
                               edgecolor='#30363D', boxstyle='round,pad=0.5'),
                     verticalalignment='bottom', color='#C9D1D9')

            plt.tight_layout(rect=[0, 0.10, 1, 0.95])

        return {
            "model":   model_3d,
            "r2":      round(r2, 4),
            "n_train": len(X_train),
            "n_test":  len(X_test),
            "peak_magnitude": round(float(np.max(S21_Grid)), 3),
            "fig":     fig,
            "error":   None,
        }

    except Exception as e:
        return {"error": str(e), "fig": None}
