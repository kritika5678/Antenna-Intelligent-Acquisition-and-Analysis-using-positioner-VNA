"""
RF Intelligence Platform — Core Data Engine
Handles: parsing, parameter extraction, SQLite storage, preprocessing
"""

import os
import re
import time
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.signal import find_peaks, savgol_filter


# ─────────────────────────────────────────────────────────────
# DATABASE
# ─────────────────────────────────────────────────────────────

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..", "data", "database", "rf_data.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS files (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT, filepath TEXT, data_type TEXT,
        n_points INTEGER, loaded_at TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS parameters (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_id INTEGER, param_name TEXT, param_value REAL,
        param_unit TEXT, computed_at TEXT,
        FOREIGN KEY(file_id) REFERENCES files(id)
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS ml_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_at TEXT, model_name TEXT, metric_name TEXT,
        metric_value REAL, details TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT, details TEXT, timestamp TEXT
    )""")
    conn.commit()
    conn.close()

def log_history(action, details=""):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT INTO history (action,details,timestamp) VALUES (?,?,?)",
                 (action, details, datetime.now().isoformat()))
    conn.commit(); conn.close()

def save_file_record(filename, filepath, data_type, n_points):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO files (filename,filepath,data_type,n_points,loaded_at) VALUES (?,?,?,?,?)",
              (filename, filepath, data_type, n_points, datetime.now().isoformat()))
    fid = c.lastrowid
    conn.commit(); conn.close()
    return fid

def save_parameters(file_id, params: dict):
    conn = sqlite3.connect(DB_PATH)
    ts = datetime.now().isoformat()
    for name, (value, unit) in params.items():
        conn.execute(
            "INSERT INTO parameters (file_id,param_name,param_value,param_unit,computed_at) VALUES (?,?,?,?,?)",
            (file_id, name, float(value) if value is not None else None, unit, ts))
    conn.commit(); conn.close()

def save_ml_result(model_name, metric_name, metric_value, details=""):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO ml_results (run_at,model_name,metric_name,metric_value,details) VALUES (?,?,?,?,?)",
        (datetime.now().isoformat(), model_name, metric_name, metric_value, details))
    conn.commit(); conn.close()

def get_all_parameters():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("""
        SELECT f.filename, f.data_type, p.param_name, p.param_value, p.param_unit
        FROM parameters p JOIN files f ON p.file_id = f.id
        ORDER BY f.loaded_at DESC
    """, conn)
    conn.close()
    return df

def get_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM history ORDER BY timestamp DESC LIMIT 100", conn)
    conn.close()
    return df


# ─────────────────────────────────────────────────────────────
# FILE TYPE DETECTOR
# ─────────────────────────────────────────────────────────────

def detect_data_type(filepath):
    """Heuristically determine what type of RF data is in the CSV."""
    fname = os.path.basename(filepath).lower()

    # Filename clues
    if "s11" in fname:               return "S11"
    if "s21" in fname:               return "S21"
    if "gain" in fname:              return "Gain"
    if "3dallfreq" in fname:         return "3D_AllFreq"
    if "3drad" in fname:             return "3D_SingleFreq"
    if "2d" in fname:                return "2D"

    # Content sniff
    try:
        with open(filepath) as f:
            first = f.read(512)
        lines = [l.strip() for l in first.split('\n') if l.strip()]
        if not lines:
            return "Unknown"
        row0 = [float(x) for x in lines[0].split(',') if x.strip()]

        # AllFreq marker: first value ~333 or large integer, row has many values
        first_line_cols = len(lines[0].split(','))
        if first_line_cols >= 8 and 100 < row0[0] < 10000:
            return "3D_AllFreq"

        # Single freq 3D: row0 starts with 0.0 and has 4 cols
        if first_line_cols == 4 and row0[0] == 0.0:
            return "3D_SingleFreq"

        # S11: 2-col, col0 > 1e8 (Hz), col1 negative dB
        if first_line_cols == 2 and row0[0] > 1e8:
            if row0[1] < 0:
                return "S11"

        # Gain / S21: 2-col, col0 small angle or small freq
        if first_line_cols == 2 and row0[0] < 400:
            return "Gain"

    except Exception:
        pass

    return "Unknown"


# ─────────────────────────────────────────────────────────────
# PARSERS
# ─────────────────────────────────────────────────────────────

def parse_s11(filepath):
    df = pd.read_csv(filepath, header=None, names=["Freq_Hz", "S11_dB"])
    df = df.dropna().sort_values("Freq_Hz").reset_index(drop=True)
    df["Freq_GHz"] = df["Freq_Hz"] / 1e9
    return df

def parse_gain(filepath):
    df = pd.read_csv(filepath, header=None, names=["Angle_deg", "Gain_dBi"])
    df = df.dropna().sort_values("Angle_deg").reset_index(drop=True)
    return df

def parse_s21(filepath):
    df = pd.read_csv(filepath, header=None, names=["Freq_Hz", "S21_dB"])
    df = df.dropna().sort_values("Freq_Hz").reset_index(drop=True)
    df["Freq_GHz"] = df["Freq_Hz"] / 1e9
    return df

def parse_3d_allfreq(filepath):
    with open(filepath, newline="") as f:
        lines = [l.strip() for l in f if l.strip()]
    hdr     = np.array([float(x) for x in lines[0].split(",")])
    n_freqs = int(hdr[3])
    block_sz = n_freqs + 1
    freq_row = np.array([float(x) for x in lines[1].split(",")])
    freqs    = freq_row[1: 1 + n_freqs]
    elev_row = np.array([float(x) for x in lines[2].split(",")])
    elevs    = np.array([elev_row[1], elev_row[block_sz+1], elev_row[2*block_sz+1]])
    phi_azs, gains = [], []
    for line in lines[3:]:
        vals = np.array([float(x) for x in line.split(",")])
        phi_azs.append(vals[0])
        g1 = vals[1          : 1 + n_freqs]
        g2 = vals[block_sz+1 : block_sz+1 + n_freqs]
        g3 = vals[2*block_sz+1 : 2*block_sz+1 + n_freqs]
        gains.append(np.stack([g1, g2, g3]))
    return freqs, elevs, np.array(phi_azs), np.stack(gains)

def parse_3d_singlefreq(filepath):
    fname   = os.path.basename(filepath)
    freq_hz = float(re.split(r'[_.]', fname)[0]) if re.match(r'^\d+', fname) else 0.0
    df      = pd.read_csv(filepath, header=None, dtype=float)
    elevs   = df.iloc[0, 1:].values
    phi_azs = df.iloc[1:, 0].values
    gains   = df.iloc[1:, 1:].values
    return freq_hz, phi_azs, elevs, gains

def load_file(filepath):
    dtype = detect_data_type(filepath)
    t0    = time.time()
    result = {"dtype": dtype, "filepath": filepath,
               "filename": os.path.basename(filepath)}
    try:
        if dtype == "S11":
            result["data"] = parse_s11(filepath)
            result["n_points"] = len(result["data"])
        elif dtype == "Gain":
            result["data"] = parse_gain(filepath)
            result["n_points"] = len(result["data"])
        elif dtype == "S21":
            result["data"] = parse_s21(filepath)
            result["n_points"] = len(result["data"])
        elif dtype == "3D_AllFreq":
            freqs, elevs, phi_azs, cube = parse_3d_allfreq(filepath)
            result["freqs"]   = freqs
            result["elevs"]   = elevs
            result["phi_azs"] = phi_azs
            result["cube"]    = cube
            result["n_points"] = len(freqs) * len(phi_azs) * 3
        elif dtype == "3D_SingleFreq":
            freq_hz, phi_azs, elevs, gains = parse_3d_singlefreq(filepath)
            result["freq_hz"]  = freq_hz
            result["phi_azs"]  = phi_azs
            result["elevs"]    = elevs
            result["gains"]    = gains
            result["n_points"] = len(phi_azs) * len(elevs)
        else:
            result["data"] = pd.read_csv(filepath, header=None)
            result["n_points"] = len(result["data"])
        result["load_time"] = time.time() - t0
        result["error"] = None
    except Exception as e:
        result["error"] = str(e)
        result["n_points"] = 0
    return result


# ─────────────────────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────────────────────

def preprocess(df, remove_duplicates=True, handle_missing=True,
               remove_outliers=True, smooth=True, normalize=None):
    report = {}
    original_len = len(df)

    if handle_missing:
        before = df.isnull().sum().sum()
        df = df.ffill().bfill()
        report["missing_filled"] = int(before)

    if remove_duplicates:
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        report["duplicates_removed"] = before - len(df)

    if remove_outliers:
        numeric = df.select_dtypes(include=np.number)
        mask = pd.Series([True] * len(df))
        for col in numeric.columns:
            q1, q3 = numeric[col].quantile(0.25), numeric[col].quantile(0.75)
            iqr = q3 - q1
            mask &= (numeric[col] >= q1 - 3*iqr) & (numeric[col] <= q3 + 3*iqr)
        removed = (~mask).sum()
        df = df[mask].reset_index(drop=True)
        report["outliers_removed"] = int(removed)

    if smooth and len(df) > 10:
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols[1:]:  # skip index/freq col
            win = min(11, len(df)//4*2+1)
            if win >= 5 and win % 2 == 1:
                df[col] = savgol_filter(df[col].values, win, 3)
        report["smoothing"] = "Savitzky-Golay (win=11, poly=3)"

    if normalize == "minmax":
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols[1:]:
            mn, mx = df[col].min(), df[col].max()
            if mx > mn:
                df[col] = (df[col] - mn) / (mx - mn)
        report["normalization"] = "Min-Max [0,1]"
    elif normalize == "standard":
        numeric_cols = df.select_dtypes(include=np.number).columns
        for col in numeric_cols[1:]:
            mu, sig = df[col].mean(), df[col].std()
            if sig > 0:
                df[col] = (df[col] - mu) / sig
        report["normalization"] = "Standard (Z-score)"

    report["rows_before"] = original_len
    report["rows_after"]  = len(df)
    return df, report


# ─────────────────────────────────────────────────────────────
# RF PARAMETER EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_s11_params(df):
    freq  = df["Freq_GHz"].values
    s11   = df["S11_dB"].values
    params = {}

    # Resonant frequency (global minimum)
    best_idx = np.argmin(s11)
    params["Resonant_Freq_GHz"]   = (round(freq[best_idx], 4), "GHz")
    params["Min_S11_dB"]          = (round(s11[best_idx], 3), "dB")

    # Return loss
    params["Return_Loss_dB"]      = (round(-s11[best_idx], 3), "dB")

    # VSWR
    gamma = 10 ** (s11[best_idx] / 20.0)
    gamma = min(abs(gamma), 0.9999)
    vswr  = (1 + gamma) / (1 - gamma)
    params["VSWR"]                = (round(vswr, 3), "")

    # -10 dB Bandwidth
    below = s11 <= -10.0
    trans = np.diff(below.astype(int))
    starts = list(np.where(trans == 1)[0] + 1)
    ends   = list(np.where(trans == -1)[0] + 1)
    if below[0]:  starts = [0] + starts
    if below[-1]: ends   = ends + [len(below)-1]
    bw_total = sum(freq[e] - freq[s] for s, e in zip(starts, ends)) if starts and ends else 0
    params["BW_-10dB_MHz"]        = (round(bw_total * 1000, 2), "MHz")
    params["Avg_S11_dB"]          = (round(s11.mean(), 3), "dB")
    return params

def extract_gain_params(df):
    angle = df["Angle_deg"].values
    gain  = df["Gain_dBi"].values
    params = {}

    best_idx = np.argmax(gain)
    params["Peak_Gain_dBi"]       = (round(gain[best_idx], 3), "dBi")
    params["Peak_Angle_deg"]      = (round(angle[best_idx], 2), "deg")
    params["Avg_Gain_dBi"]        = (round(gain.mean(), 3), "dBi")
    params["Gain_Ripple_dB"]      = (round(gain.max() - gain.min(), 3), "dB")
    params["Min_Gain_dBi"]        = (round(gain.min(), 3), "dBi")

    # HPBW
    half_power = gain[best_idx] - 3.0
    lo = hi = None
    for i in range(best_idx, 0, -1):
        if gain[i] <= half_power:
            lo = angle[i]; break
    for i in range(best_idx, len(gain)):
        if gain[i] <= half_power:
            hi = angle[i]; break
    if lo and hi:
        params["HPBW_deg"] = (round(hi - lo, 3), "deg")
    return params

def extract_s21_params(df):
    freq = df["Freq_GHz"].values
    s21  = df["S21_dB"].values
    params = {}

    params["Peak_S21_dB"]         = (round(s21.max(), 3), "dB")
    params["Peak_S21_Freq_GHz"]   = (round(freq[np.argmax(s21)], 4), "GHz")
    params["Insertion_Loss_dB"]   = (round(-s21.max(), 3), "dB")
    params["Avg_S21_dB"]          = (round(s21.mean(), 3), "dB")

    # Passband (-3 dB from peak)
    peaks_idx, _ = find_peaks(s21, prominence=1.5)
    params["Num_Transmission_Peaks"] = (len(peaks_idx), "")
    return params

def extract_parameters(file_record):
    dtype = file_record["dtype"]
    if dtype == "S11" and "data" in file_record:
        return extract_s11_params(file_record["data"])
    elif dtype == "Gain" and "data" in file_record:
        return extract_gain_params(file_record["data"])
    elif dtype == "S21" and "data" in file_record:
        return extract_s21_params(file_record["data"])
    elif dtype == "3D_AllFreq" and "cube" in file_record:
        cube = file_record["cube"]
        freqs_ghz = file_record["freqs"] / 1e9
        peak_gain_vs_freq = cube.max(axis=(0, 1))
        best_fi = np.argmax(peak_gain_vs_freq)
        return {
            "Peak_Gain_dBi":        (round(float(peak_gain_vs_freq[best_fi]), 3), "dBi"),
            "Best_Freq_GHz":        (round(float(freqs_ghz[best_fi]), 4), "GHz"),
            "Mean_Peak_Gain_dBi":   (round(float(peak_gain_vs_freq.mean()), 3), "dBi"),
            "Gain_Variation_dB":    (round(float(peak_gain_vs_freq.max()-peak_gain_vs_freq.min()), 3), "dB"),
            "Freq_Range_Start_GHz": (round(float(freqs_ghz[0]), 3), "GHz"),
            "Freq_Range_End_GHz":   (round(float(freqs_ghz[-1]), 3), "GHz"),
        }
    elif dtype == "3D_SingleFreq" and "gains" in file_record:
        gn = file_record["gains"]
        ri, ci = np.unravel_index(gn.argmax(), gn.shape)
        return {
            "Peak_Gain_dBi":   (round(float(gn.max()), 3), "dBi"),
            "Min_Gain_dBi":    (round(float(gn.min()), 3), "dBi"),
            "Avg_Gain_dBi":    (round(float(gn.mean()), 3), "dBi"),
            "Dynamic_Range_dB":(round(float(gn.max()-gn.min()), 3), "dB"),
            "Freq_GHz":        (round(file_record.get("freq_hz", 0)/1e9, 4), "GHz"),
        }
    return {}


# ─────────────────────────────────────────────────────────────
# INSIGHTS ENGINE
# ─────────────────────────────────────────────────────────────

def generate_insights(file_record, params):
    dtype    = file_record["dtype"]
    fname    = file_record["filename"]
    insights = []

    if dtype == "S11":
        rf = params.get("Resonant_Freq_GHz", (None,))[0]
        rl = params.get("Return_Loss_dB",    (None,))[0]
        bw = params.get("BW_-10dB_MHz",      (None,))[0]
        vs = params.get("VSWR",              (None,))[0]
        if rf: insights.append(f"📡 Resonant frequency detected at {rf} GHz with return loss of {rl} dB.")
        if bw: insights.append(f"📶 Impedance bandwidth (−10 dB): {bw} MHz — {'wide' if bw > 500 else 'narrow'} band.")
        if vs:
            quality = "excellent match" if vs < 1.5 else ("good match" if vs < 2.0 else "poor match — consider tuning")
            insights.append(f"🔁 VSWR = {vs} → {quality}.")

    elif dtype == "Gain":
        pg = params.get("Peak_Gain_dBi", (None,))[0]
        hb = params.get("HPBW_deg",      (None,))[0]
        rp = params.get("Gain_Ripple_dB",(None,))[0]
        if pg: insights.append(f"📈 Peak gain: {pg} dBi — {'high gain antenna' if pg > 8 else 'moderate gain'}.")
        if hb: insights.append(f"🔦 Half-power beamwidth (HPBW): {hb}° — {'narrow beam (directive)' if hb < 5 else 'wide beam'}.")
        if rp: insights.append(f"〰️ Gain ripple: {rp} dB — {'stable pattern' if rp < 5 else 'significant variation across angles'}.")

    elif dtype == "3D_AllFreq":
        pg = params.get("Peak_Gain_dBi",      (None,))[0]
        bf = params.get("Best_Freq_GHz",       (None,))[0]
        gv = params.get("Gain_Variation_dB",   (None,))[0]
        if pg: insights.append(f"🌐 Best gain across all frequencies: {pg} dBi at {bf} GHz.")
        if gv: insights.append(f"📊 Gain varies by {gv} dB across the full frequency sweep.")

    if not insights:
        insights.append(f"ℹ️ File '{fname}' loaded as type '{dtype}'. Run parameter extraction for detailed analysis.")

    insights.append("💡 Recommendation: Cross-check extracted parameters against design specifications for pass/fail classification.")
    return insights
