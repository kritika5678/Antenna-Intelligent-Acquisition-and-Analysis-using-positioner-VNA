"""
RF Intelligence Platform — Deep Insights Engine
================================================
Generates detailed, engineer-level conclusions from extracted parameters.

HOW IT WORKS:
- Each function receives extracted parameters for one file
- Rules are based on real RF engineering thresholds
- Returns structured dict with: findings, severity, recommendations
- Severity levels: PASS (green), WARNING (yellow), FAIL (red), INFO (blue)

THRESHOLDS USED (industry standard):
  S11:  Good match    = S11 <= -15 dB,  VSWR <= 1.5
        Acceptable    = S11 <= -10 dB,  VSWR <= 2.0
        Poor          = S11 >  -10 dB,  VSWR >  2.0
  Gain: High gain     = > 8 dBi
        Moderate      = 3 to 8 dBi
        Low gain      = < 3 dBi
  BW:   Wideband      = > 500 MHz
        Narrowband    = < 100 MHz
"""

import numpy as np
from datetime import datetime


# ── Severity levels ───────────────────────────────────────────
PASS    = "PASS"
WARNING = "WARNING"
FAIL    = "FAIL"
INFO    = "INFO"


def _finding(severity, category, message, recommendation=""):
    """Create a structured finding dict."""
    return {
        "severity":       severity,
        "category":       category,
        "message":        message,
        "recommendation": recommendation,
        "timestamp":      datetime.now().strftime("%H:%M:%S")
    }


# ─────────────────────────────────────────────────────────────
# S11 DEEP ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_s11(params: dict, filename: str) -> dict:
    """
    Generate deep engineering insights for S11 data.

    Parameters analysed:
    - Resonant frequency → band identification
    - Return loss → match quality classification
    - VSWR → impedance match rating
    - Bandwidth → wideband vs narrowband classification
    - Average S11 → overall frequency response quality
    """
    findings = []
    score    = 100   # starts at 100, deducted for issues

    rf  = params.get("Resonant_Freq_GHz",  (None,))[0]
    rl  = params.get("Return_Loss_dB",     (None,))[0]
    s11 = params.get("Min_S11_dB",         (None,))[0]
    vs  = params.get("VSWR",               (None,))[0]
    bw  = params.get("BW_-10dB_MHz",       (None,))[0]
    avg = params.get("Avg_S11_dB",         (None,))[0]

    # ── Resonant frequency → band identification ──────────────
    if rf is not None:
        band = _identify_band(rf)
        findings.append(_finding(INFO, "Frequency Band",
            f"Resonant frequency {rf:.4f} GHz falls in the {band} band.",
            f"Verify this matches your target operating band specification."))

    # ── Return Loss / Impedance Match ─────────────────────────
    if rl is not None:
        if rl >= 20:
            findings.append(_finding(PASS, "Impedance Match",
                f"Excellent impedance match — return loss {rl:.2f} dB (≥ 20 dB threshold).",
                "No tuning required. Antenna is well-matched to 50Ω system."))
        elif rl >= 10:
            findings.append(_finding(WARNING, "Impedance Match",
                f"Acceptable impedance match — return loss {rl:.2f} dB (10–20 dB range).",
                "Consider matching network optimisation to improve beyond 20 dB."))
            score -= 15
        else:
            findings.append(_finding(FAIL, "Impedance Match",
                f"Poor impedance match — return loss only {rl:.2f} dB (< 10 dB).",
                "Significant mismatch detected. Redesign matching network or adjust feed point."))
            score -= 40

    # ── VSWR Analysis ─────────────────────────────────────────
    if vs is not None:
        if vs <= 1.2:
            findings.append(_finding(PASS, "VSWR",
                f"VSWR = {vs:.3f} — near-perfect impedance match (≤ 1.2).",
                "Excellent. Less than 0.8% power reflected back to source."))
        elif vs <= 1.5:
            findings.append(_finding(PASS, "VSWR",
                f"VSWR = {vs:.3f} — good match within acceptable limits (≤ 1.5).",
                "Power reflection < 4%. Suitable for most RF systems."))
        elif vs <= 2.0:
            findings.append(_finding(WARNING, "VSWR",
                f"VSWR = {vs:.3f} — marginal match (1.5–2.0 range).",
                "Up to 11% power reflected. Consider impedance optimisation."))
            score -= 20
        else:
            findings.append(_finding(FAIL, "VSWR",
                f"VSWR = {vs:.3f} — poor match (> 2.0). Significant power loss.",
                "Power reflection > 11%. Check feed line, connector, and ground plane."))
            score -= 35

    # ── Bandwidth Classification ──────────────────────────────
    if bw is not None:
        if bw > 1000:
            bw_type = "ultra-wideband (UWB)"
            sev = PASS
            rec = "UWB characteristic confirmed. Suitable for multi-band applications."
        elif bw > 500:
            bw_type = "wideband"
            sev = PASS
            rec = "Good bandwidth. Covers multiple sub-bands within operating range."
        elif bw > 100:
            bw_type = "moderate bandwidth"
            sev = WARNING
            rec = "Narrowband operation. Check if bandwidth meets system requirements."
            score -= 10
        else:
            bw_type = "narrowband"
            sev = FAIL
            rec = "Very narrow bandwidth. Consider slot/notch modifications to widen bandwidth."
            score -= 25
        findings.append(_finding(sev, "Bandwidth",
            f"−10 dB bandwidth = {bw:.1f} MHz — classified as {bw_type}.", rec))

    # ── Average S11 — overall frequency response ──────────────
    if avg is not None:
        if avg <= -8:
            findings.append(_finding(PASS, "Frequency Response",
                f"Good average S11 = {avg:.2f} dB across the full frequency sweep.",
                "Antenna maintains reasonable impedance match across the scan range."))
        elif avg <= -5:
            findings.append(_finding(WARNING, "Frequency Response",
                f"Average S11 = {avg:.2f} dB — moderate mismatch across sweep.",
                "Several frequencies show poor matching. Check for unwanted resonances."))
            score -= 10
        else:
            findings.append(_finding(FAIL, "Frequency Response",
                f"Poor average S11 = {avg:.2f} dB — antenna poorly matched across sweep.",
                "Fundamental matching issue. Review antenna geometry and ground plane design."))
            score -= 20

    # ── Overall classification ────────────────────────────────
    score = max(0, score)
    if score >= 80:
        classification = "PASS"
        summary = f"Antenna meets impedance matching requirements. Overall score: {score}/100."
    elif score >= 50:
        classification = "WARNING"
        summary = f"Antenna partially meets requirements. Optimisation recommended. Score: {score}/100."
    else:
        classification = "FAIL"
        summary = f"Antenna does NOT meet requirements. Redesign needed. Score: {score}/100."

    return {
        "filename":       filename,
        "dtype":          "S11",
        "findings":       findings,
        "classification": classification,
        "score":          score,
        "summary":        summary,
        "n_pass":         sum(1 for f in findings if f["severity"] == PASS),
        "n_warning":      sum(1 for f in findings if f["severity"] == WARNING),
        "n_fail":         sum(1 for f in findings if f["severity"] == FAIL),
    }


# ─────────────────────────────────────────────────────────────
# GAIN DEEP ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_gain(params: dict, filename: str) -> dict:
    """
    Generate deep engineering insights for Gain/radiation pattern data.

    Parameters analysed:
    - Peak gain → antenna type classification
    - HPBW → beam directivity assessment
    - Gain ripple → pattern stability
    - Average gain → efficiency indicator
    """
    findings = []
    score    = 100

    pg  = params.get("Peak_Gain_dBi",   (None,))[0]
    hb  = params.get("HPBW_deg",        (None,))[0]
    rp  = params.get("Gain_Ripple_dB",  (None,))[0]
    avg = params.get("Avg_Gain_dBi",    (None,))[0]
    pa  = params.get("Peak_Angle_deg",  (None,))[0]
    mn  = params.get("Min_Gain_dBi",    (None,))[0]

    # ── Peak Gain Classification ──────────────────────────────
    if pg is not None:
        if pg >= 15:
            ant_type = "high-gain directive antenna (horn/dish/array)"
            sev = PASS
        elif pg >= 8:
            ant_type = "medium-gain antenna (Yagi/patch array)"
            sev = PASS
        elif pg >= 3:
            ant_type = "moderate gain antenna (patch/dipole array)"
            sev = WARNING
            score -= 10
        elif pg >= 0:
            ant_type = "low gain antenna (dipole/monopole)"
            sev = WARNING
            score -= 20
        else:
            ant_type = "lossy/inefficient antenna — gain below 0 dBi"
            sev = FAIL
            score -= 40
        findings.append(_finding(sev, "Peak Gain",
            f"Peak gain = {pg:.3f} dBi — classified as {ant_type}.",
            "Compare with simulation/datasheet value to verify measurement accuracy."))

    # ── Beam Pointing ─────────────────────────────────────────
    if pa is not None:
        if abs(pa) <= 2:
            findings.append(_finding(PASS, "Beam Direction",
                f"Main beam points at {pa:.2f}° — well-aligned with boresight (0°).",
                "No beam squint detected. Antenna feed is symmetric."))
        elif abs(pa) <= 5:
            findings.append(_finding(WARNING, "Beam Direction",
                f"Main beam points at {pa:.2f}° — slight beam squint detected.",
                "Minor feed asymmetry. Check substrate alignment and feed position."))
            score -= 10
        else:
            findings.append(_finding(FAIL, "Beam Direction",
                f"Main beam at {pa:.2f}° — significant beam squint detected.",
                "Serious misalignment. Check antenna orientation and feed network."))
            score -= 25

    # ── HPBW → Directivity ───────────────────────────────────
    if hb is not None:
        if hb <= 3:
            beam_type = "highly directive narrow beam"
            sev = PASS
            rec = "Suitable for point-to-point links and radar applications."
        elif hb <= 10:
            beam_type = "directive beam"
            sev = PASS
            rec = "Good directivity for base station or sector antenna applications."
        elif hb <= 30:
            beam_type = "moderate beamwidth"
            sev = WARNING
            rec = "Moderate directivity. Check if beamwidth meets coverage requirements."
            score -= 5
        else:
            beam_type = "wide beam (low directivity)"
            sev = INFO
            rec = "Wide coverage pattern. Suitable for broadcast/omnidirectional applications."
        findings.append(_finding(sev, "Beamwidth (HPBW)",
            f"HPBW = {hb:.3f}° — {beam_type}.", rec))

        # Directivity estimate from HPBW
        D_est = 41253 / (hb * hb)
        D_dBi = 10 * np.log10(D_est)
        findings.append(_finding(INFO, "Directivity Estimate",
            f"Estimated directivity ≈ {D_dBi:.2f} dBi (from HPBW, assuming symmetric beam).",
            "Cross-check with 3D pattern measurement for accurate directivity."))

    # ── Gain Ripple → Pattern Stability ──────────────────────
    if rp is not None:
        if rp <= 3:
            findings.append(_finding(PASS, "Pattern Stability",
                f"Gain ripple = {rp:.2f} dB — very stable radiation pattern.",
                "Smooth pattern with minimal side lobe interference."))
        elif rp <= 8:
            findings.append(_finding(WARNING, "Pattern Stability",
                f"Gain ripple = {rp:.2f} dB — moderate pattern variation.",
                "Some side lobes present. Consider absorber or geometry modification."))
            score -= 15
        else:
            findings.append(_finding(FAIL, "Pattern Stability",
                f"Gain ripple = {rp:.2f} dB — highly irregular radiation pattern.",
                "Severe pattern distortion. Check for multipath reflections in measurement setup."))
            score -= 30

    # ── F/B Ratio from peak vs minimum ───────────────────────
    if pg is not None and mn is not None:
        fb = pg - mn
        if fb >= 20:
            findings.append(_finding(PASS, "Front-to-Back Ratio",
                f"F/B ratio ≈ {fb:.2f} dB — excellent back-radiation suppression.",
                "Strong directivity towards main beam. Good for interference rejection."))
        elif fb >= 10:
            findings.append(_finding(WARNING, "Front-to-Back Ratio",
                f"F/B ratio ≈ {fb:.2f} dB — moderate back radiation.",
                "Some energy radiated towards the back. Ground plane modification may help."))
            score -= 10
        else:
            findings.append(_finding(FAIL, "Front-to-Back Ratio",
                f"F/B ratio ≈ {fb:.2f} dB — poor front-to-back performance.",
                "Significant back radiation. Review reflector design or add ground plane."))
            score -= 20

    score = max(0, score)
    classification = "PASS" if score >= 80 else ("WARNING" if score >= 50 else "FAIL")
    summary = f"Radiation pattern analysis complete. Overall score: {score}/100."

    return {
        "filename":       filename,
        "dtype":          "Gain",
        "findings":       findings,
        "classification": classification,
        "score":          score,
        "summary":        summary,
        "n_pass":         sum(1 for f in findings if f["severity"] == PASS),
        "n_warning":      sum(1 for f in findings if f["severity"] == WARNING),
        "n_fail":         sum(1 for f in findings if f["severity"] == FAIL),
    }


# ─────────────────────────────────────────────────────────────
# 3D ALLFREQ DEEP ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_3d_allfreq(params: dict, filename: str) -> dict:
    """Deep insights for 3D AllFreq gain cube data."""
    findings = []
    score    = 100

    pg  = params.get("Peak_Gain_dBi",        (None,))[0]
    bf  = params.get("Best_Freq_GHz",         (None,))[0]
    mg  = params.get("Mean_Peak_Gain_dBi",    (None,))[0]
    gv  = params.get("Gain_Variation_dB",     (None,))[0]
    fs  = params.get("Freq_Range_Start_GHz",  (None,))[0]
    fe  = params.get("Freq_Range_End_GHz",    (None,))[0]

    if pg is not None and bf is not None:
        band = _identify_band(bf)
        findings.append(_finding(INFO, "Best Operating Frequency",
            f"Maximum gain of {pg:.3f} dBi achieved at {bf:.4f} GHz ({band} band).",
            f"Design the system to operate at or near {bf:.3f} GHz for best performance."))
        if pg >= 10:
            findings.append(_finding(PASS, "Peak Gain",
                f"Peak gain {pg:.3f} dBi — high gain antenna confirmed.",
                "Suitable for long-range communication or precision measurement."))
        elif pg >= 5:
            findings.append(_finding(WARNING, "Peak Gain",
                f"Peak gain {pg:.3f} dBi — moderate gain across frequency sweep.",
                "Consider antenna array or reflector to boost gain if higher gain required."))
            score -= 15
        else:
            findings.append(_finding(FAIL, "Peak Gain",
                f"Peak gain only {pg:.3f} dBi — low gain across all frequencies.",
                "Review antenna design. Low gain may indicate feed mismatch or lossy substrate."))
            score -= 30

    if gv is not None:
        if gv <= 5:
            findings.append(_finding(PASS, "Gain Flatness",
                f"Gain variation = {gv:.2f} dB — very flat response across frequency.",
                "Consistent performance across the full band. Ideal for wideband systems."))
        elif gv <= 10:
            findings.append(_finding(WARNING, "Gain Flatness",
                f"Gain variation = {gv:.2f} dB — moderate gain roll-off across band.",
                "Some frequencies perform significantly better. Consider equalisation."))
            score -= 15
        else:
            findings.append(_finding(FAIL, "Gain Flatness",
                f"Gain variation = {gv:.2f} dB — large gain fluctuation across band.",
                "Highly non-uniform response. Antenna may have multiple resonances or spurious modes."))
            score -= 25

    if mg is not None:
        findings.append(_finding(
            INFO, "Mean Performance",
            f"Average peak gain across all {int((fe-fs)*135/17) if fs and fe else 'N'} "
            f"frequencies = {mg:.3f} dBi.",
            "This represents the typical performance across the full operating band."))

    if fs is not None and fe is not None:
        span = fe - fs
        findings.append(_finding(INFO, "Frequency Coverage",
            f"Sweep covers {fs:.1f}–{fe:.1f} GHz (span = {span:.1f} GHz).",
            f"Band: {_identify_band((fs+fe)/2)}. Full characterisation complete."))

    score = max(0, score)
    classification = "PASS" if score >= 80 else ("WARNING" if score >= 50 else "FAIL")
    return {
        "filename":       filename,
        "dtype":          "3D_AllFreq",
        "findings":       findings,
        "classification": classification,
        "score":          score,
        "summary":        f"3D frequency sweep analysis complete. Score: {score}/100.",
        "n_pass":         sum(1 for f in findings if f["severity"] == PASS),
        "n_warning":      sum(1 for f in findings if f["severity"] == WARNING),
        "n_fail":         sum(1 for f in findings if f["severity"] == FAIL),
    }


# ─────────────────────────────────────────────────────────────
# PASS / WARNING / FAIL CLASSIFIER
# ─────────────────────────────────────────────────────────────

def classify_measurement(params: dict, dtype: str) -> dict:
    """
    ML-style rule-based classifier.
    Returns: Pass / Warning / Fail with confidence % and reason.

    This is the 'Auto Classification' feature from the spec.
    Based on industry RF test standards.
    """
    reasons = []
    fail_count = warn_count = pass_count = 0

    if dtype == "S11":
        s11 = params.get("Min_S11_dB",    (None,))[0]
        vs  = params.get("VSWR",          (None,))[0]
        bw  = params.get("BW_-10dB_MHz",  (None,))[0]

        if s11 is not None:
            if s11 <= -15:   pass_count += 1; reasons.append(f"S11={s11:.1f}dB ✓")
            elif s11 <= -10: warn_count += 1; reasons.append(f"S11={s11:.1f}dB ⚠")
            else:            fail_count += 1; reasons.append(f"S11={s11:.1f}dB ✗")

        if vs is not None:
            if vs <= 1.5:    pass_count += 1; reasons.append(f"VSWR={vs:.2f} ✓")
            elif vs <= 2.0:  warn_count += 1; reasons.append(f"VSWR={vs:.2f} ⚠")
            else:            fail_count += 1; reasons.append(f"VSWR={vs:.2f} ✗")

        if bw is not None:
            if bw >= 200:    pass_count += 1; reasons.append(f"BW={bw:.0f}MHz ✓")
            elif bw >= 50:   warn_count += 1; reasons.append(f"BW={bw:.0f}MHz ⚠")
            else:            fail_count += 1; reasons.append(f"BW={bw:.0f}MHz ✗")

    elif dtype == "Gain":
        pg = params.get("Peak_Gain_dBi",  (None,))[0]
        rp = params.get("Gain_Ripple_dB", (None,))[0]

        if pg is not None:
            if pg >= 8:     pass_count += 1; reasons.append(f"Gain={pg:.1f}dBi ✓")
            elif pg >= 3:   warn_count += 1; reasons.append(f"Gain={pg:.1f}dBi ⚠")
            else:           fail_count += 1; reasons.append(f"Gain={pg:.1f}dBi ✗")

        if rp is not None:
            if rp <= 5:     pass_count += 1; reasons.append(f"Ripple={rp:.1f}dB ✓")
            elif rp <= 10:  warn_count += 1; reasons.append(f"Ripple={rp:.1f}dB ⚠")
            else:           fail_count += 1; reasons.append(f"Ripple={rp:.1f}dB ✗")

    total = pass_count + warn_count + fail_count
    if total == 0:
        return {"label": "UNKNOWN", "confidence": 0, "reasons": ["Insufficient parameters"]}

    if fail_count > 0:
        label      = "FAIL"
        confidence = round((fail_count / total) * 100)
    elif warn_count > 0:
        label      = "WARNING"
        confidence = round(((warn_count + pass_count * 0.5) / total) * 100)
    else:
        label      = "PASS"
        confidence = round((pass_count / total) * 100)

    return {
        "label":      label,
        "confidence": confidence,
        "reasons":    reasons,
        "pass_count": pass_count,
        "warn_count": warn_count,
        "fail_count": fail_count,
    }


# ─────────────────────────────────────────────────────────────
# HELPER: Band Identification
# ─────────────────────────────────────────────────────────────

def _identify_band(freq_ghz: float) -> str:
    """Map frequency to standard RF band name."""
    bands = [
        (0.003, 0.03,   "ELF"),
        (0.03,  0.3,    "MF/HF"),
        (0.3,   1.0,    "UHF (300 MHz–1 GHz)"),
        (1.0,   2.0,    "L-band (1–2 GHz)"),
        (2.0,   4.0,    "S-band (2–4 GHz)"),
        (4.0,   8.0,    "C-band (4–8 GHz)"),
        (8.0,   12.0,   "X-band (8–12 GHz)"),
        (12.0,  18.0,   "Ku-band (12–18 GHz)"),
        (18.0,  26.5,   "K-band (18–26.5 GHz)"),
        (26.5,  40.0,   "Ka-band (26.5–40 GHz)"),
        (40.0,  75.0,   "V-band (40–75 GHz)"),
        (75.0,  110.0,  "W-band (75–110 GHz)"),
    ]
    for lo, hi, name in bands:
        if lo <= freq_ghz < hi:
            return name
    return f"{'millimeter-wave' if freq_ghz > 30 else 'sub-GHz'} ({freq_ghz:.2f} GHz)"


# ─────────────────────────────────────────────────────────────
# MASTER DISPATCHER
# ─────────────────────────────────────────────────────────────

def run_full_analysis(file_record: dict) -> dict:
    """
    Run complete insights analysis for any file type.
    Called from the GUI Insights tab.
    Returns a full analysis dict ready for display.
    """
    dtype    = file_record.get("dtype", "Unknown")
    fname    = file_record.get("filename", "unknown")
    params   = file_record.get("params", {})

    if not params:
        return {
            "filename": fname,
            "dtype":    dtype,
            "findings": [_finding(INFO, "Status",
                "No parameters extracted yet.",
                "Go to Load Data tab and click 'Extract All Parameters' first.")],
            "classification": "UNKNOWN",
            "score":    0,
            "summary":  "Run parameter extraction first.",
            "n_pass": 0, "n_warning": 0, "n_fail": 0,
        }

    # Route to correct analyser
    if dtype == "S11":
        result = analyse_s11(params, fname)
    elif dtype == "Gain":
        result = analyse_gain(params, fname)
    elif dtype in ("3D_AllFreq", "3D_SingleFreq"):
        result = analyse_3d_allfreq(params, fname)
    else:
        result = {
            "filename": fname, "dtype": dtype,
            "findings": [_finding(INFO, "Data Type",
                f"Deep analysis not yet implemented for type '{dtype}'.",
                "S11, Gain, and 3D AllFreq analysis are fully supported.")],
            "classification": "INFO",
            "score": 50, "summary": "Partial analysis.",
            "n_pass": 0, "n_warning": 0, "n_fail": 0,
        }

    # Add Pass/Warning/Fail classification
    result["classification_detail"] = classify_measurement(params, dtype)
    return result
