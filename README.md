# RF Intelligence Platform

**Intelligent antenna measurement analysis with RF parameters, ML prediction, custom queries, and radiation-pattern visualisation.**

---

## Quick Start

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Run the application
```bash
python src/main.py
```

### 3. Run tests
```bash
PYTHONPATH=src python3 -m unittest discover tests/
```

---

## Folder Structure

```
rf_system/
├── data/
│   ├── samples/               ← Contains all your .csv dataset files
│   └── database/
│       └── rf_data.db         ← SQLite database (auto-created)
│
├── src/
│   ├── main.py                ← Entry point — run this
│   ├── core/
│   │   ├── engine.py          ← Parser · extractor · DB · insights
│   │   ├── insights_engine.py ← Engineering pass/warn/fail rules
│   │   ├── ml_engine.py       ← ML models · custom queries · radiation plots
│   │   └── plotly_engine.py   ← Interactive browser visualisations
│   │
│   └── gui/
│       ├── main_window.py     ← Main window + sidebar navigation
│       ├── stylesheet.py      ← Black/white theme stylesheets
│       ├── tab_dashboard.py   ← Live KPI dashboard
│       ├── tab_upload.py      ← File import + parameter extraction
│       ├── tab_preprocessing.py← Cleaning pipeline
│       ├── tab_visualization.py← Matplotlib plots
│       ├── tab_interactive_viz.py← Plotly radiation patterns & overlays
│       ├── tab_insights.py    ← Engineering findings and recommendations
│       ├── tab_ml.py          ← ML models + result plots
│       └── tab_reports.py     ← PDF / CSV / Excel export
│
├── tests/                     ← Unit and integration tests
├── requirements.txt
└── README.md
```

---

## Supported CSV File Types

| Type | Detection Method | Parameters Extracted |
|---|---|---|
| S11 | Filename contains "s11" or 2-col Hz/dB format | Resonant Freq, Return Loss, BW, VSWR |
| Gain | Filename contains "gain" or angle/dBi format | Peak Gain, HPBW, Ripple, Avg Gain |
| S21 | Filename contains "s21" | Insertion Loss, Peaks, Passband |
| 3D AllFreq | Wide-format with 408-col rows | Peak Gain, Best Freq, Gain Variation |
| 3D SingleFreq | 8-row phi×elev matrix | Peak Gain, Dynamic Range, F/B Ratio |

---

## Workflow

1. **Load Data** — import your CSV files (single / multiple / folder)
2. Click **Extract All Parameters** — runs RF parameter extraction
3. **Preprocess** — optional noise filtering, outlier removal, normalisation
4. **Visualize** — auto-plots based on detected data type
5. **Interactive Plots** — browser-based heatmaps, overlays, and radiation patterns
6. **Insights** — readable pass/warning/fail engineering recommendations
7. **ML Analysis** — train models, enter custom angle/frequency values, and view predictions
8. **Reports** — export full PDF / CSV / Excel report

Use the sidebar **White Mode / Black Mode** toggle to switch between the dark RF-lab interface and a clean monochrome presentation mode.

---

## ML Analysis and Custom Entry

The ML tab supports both uploaded-file training and custom user-entered prediction points:

| ML Tab | Custom Input | Output |
|---|---|---|
| S11 Random Forest | New frequency in GHz | Predicted S11, VSWR, S11 curve, VSWR curve |
| Gain SVR | New angle in degrees | Predicted gain, peak gain, 2D polar pattern, approximate 3D surface |
| S21 Random Forest | Angle + frequency | Target S21 and polar radiation pattern at the target frequency |
| 3D Random Forest | Angle + frequency | Predicted radiation magnitude, 2D polar pattern, and 3D radiation surface |

Use the **Custom Entry** row inside each ML sub-tab. The query buttons are separate from the train buttons so you can enter new values without editing or uploading another CSV.

---

## Radiation Pattern Visualisations

Radiation patterns are available in multiple places:

- **Static Plots > Gain - Radiation Pattern**: rectangular gain curve plus polar pattern.
- **Static Plots > 3D - Radiation Pattern (Polar)**: best-frequency 3D polar cut.
- **Static Plots > 3D - Radiation Pattern Surface**: true 3D radiation surface using measured azimuth/elevation cuts, interpolated only for visual smoothness.
- **Static Plots > All Files - Radiation Patterns**: polar radiation patterns for every loaded Gain/3D file on one screen.
- **Interactive Plots > Gain Pattern**: interactive polar radiation pattern in the browser.
- **Interactive Plots > Frequency Sweep Animation**: animated radiation pattern across frequency for 3D AllFreq files.
- **ML Analysis > Gain**: SVR prediction with polar radiation pattern.
- **ML Analysis > S21**: target-frequency polar pattern.
- **ML Analysis > 3D**: custom angle/frequency radiation pattern and 3D radiation surface.

S11 files do not contain angle data, so the ML S11 view shows impedance and VSWR rather than a radiation pattern.

---

## Technologies

Python · PyQt6 · Matplotlib · NumPy · Pandas · SciPy · Scikit-Learn · SQLite · ReportLab

---

## Quality Checks

The project includes focused tests for the custom ML query functions and the UI layout regressions that can make controls look unclickable or text unreadable:

```bash
PYTHONPATH=src python3 -m unittest discover tests/
python3 -m py_compile src/core/ml_engine.py src/gui/main_window.py src/gui/tab_ml.py src/gui/tab_visualization.py src/gui/tab_insights.py src/gui/stylesheet.py
```
