"""
RF Intelligence Platform — Reports Tab
PDF export via ReportLab, CSV and Excel export
"""

import os
import io
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QCheckBox, QFileDialog, QProgressBar, QTextEdit,
    QScrollArea, QSizePolicy
)
from PyQt6.QtCore import Qt

from core.engine import get_all_parameters, get_history, log_history

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "..", "data", "database", "rf_data.db")

MPL_STYLE = {
    "figure.facecolor": "#161B22", "axes.facecolor": "#0D1117",
    "axes.edgecolor": "#30363D", "axes.labelcolor": "#8B949E",
    "axes.titlecolor": "#C9D1D9", "axes.grid": True,
    "grid.color": "#21262D", "grid.linestyle": "--",
    "xtick.color": "#8B949E", "ytick.color": "#8B949E",
    "text.color": "#C9D1D9",
}


class ReportsTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []
        self._build_ui()

    def set_files(self, records):
        self.file_records = records

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(20)

        top = QHBoxLayout()
        top.setSpacing(16)

        # ── Options ───────────────────────────────────────────
        opt_frame = QFrame()
        opt_frame.setObjectName("card")
        opt_frame.setFixedWidth(260)
        opt_lay = QVBoxLayout(opt_frame)
        opt_lay.setContentsMargins(16, 16, 16, 16)
        opt_lay.setSpacing(12)

        QLabel("REPORT CONTENTS").setObjectName("card_title")
        lbl = QLabel("REPORT CONTENTS")
        lbl.setObjectName("card_title")
        opt_lay.addWidget(lbl)

        self._chk_params   = QCheckBox("RF Parameters Table")
        self._chk_plots    = QCheckBox("Visualisation Plots")
        self._chk_ml       = QCheckBox("ML Analysis Results")
        self._chk_insights = QCheckBox("AI Insights & Recommendations")
        self._chk_history  = QCheckBox("Processing History")
        for chk in [self._chk_params, self._chk_plots,
                    self._chk_ml, self._chk_insights, self._chk_history]:
            chk.setChecked(True)
            chk.setObjectName("muted")
            opt_lay.addWidget(chk)

        opt_lay.addSpacing(12)
        fmt_lbl = QLabel("EXPORT FORMAT")
        fmt_lbl.setObjectName("card_title")
        opt_lay.addWidget(fmt_lbl)

        pdf_btn = QPushButton("📄  Export PDF Report")
        pdf_btn.setObjectName("btn_primary")
        pdf_btn.clicked.connect(self._export_pdf)
        opt_lay.addWidget(pdf_btn)

        csv_btn = QPushButton("📊  Export Parameters CSV")
        csv_btn.setObjectName("btn_secondary")
        csv_btn.clicked.connect(self._export_csv)
        opt_lay.addWidget(csv_btn)

        xlsx_btn = QPushButton("📗  Export Excel Workbook")
        xlsx_btn.setObjectName("btn_secondary")
        xlsx_btn.clicked.connect(self._export_excel)
        opt_lay.addWidget(xlsx_btn)

        opt_lay.addStretch()
        top.addWidget(opt_frame)

        # ── Preview panel ─────────────────────────────────────
        right = QVBoxLayout()
        right.setSpacing(10)

        prev_lbl = QLabel("REPORT PREVIEW")
        prev_lbl.setObjectName("card_title")
        right.addWidget(prev_lbl)

        self._preview = QTextEdit()
        self._preview.setObjectName("log_box")
        self._preview.setReadOnly(True)
        self._preview.setMinimumHeight(300)
        right.addWidget(self._preview, 1)

        refresh_btn = QPushButton("🔄  Refresh Preview")
        refresh_btn.setObjectName("btn_secondary")
        refresh_btn.clicked.connect(self._refresh_preview)
        right.addWidget(refresh_btn)

        top.addLayout(right, 1)
        root.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        self._status = QLabel("")
        self._status.setObjectName("muted_small")
        root.addWidget(self._status)

        self._refresh_preview()

    def _refresh_preview(self):
        params_df = get_all_parameters()
        hist_df   = get_history()

        lines = []
        lines.append("=" * 60)
        lines.append("  RF INTELLIGENCE PLATFORM — ANALYSIS REPORT")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
        lines.append("=" * 60)

        if not params_df.empty and self._chk_params.isChecked():
            lines.append("\n  RF PARAMETERS SUMMARY")
            lines.append("-" * 50)
            for fname, grp in params_df.groupby("filename"):
                lines.append(f"\n  📄 {fname}  [{grp['data_type'].iloc[0]}]")
                for _, row in grp.iterrows():
                    lines.append(f"     {row['param_name']:<30}  "
                                 f"{row['param_value']:.4f}  {row['param_unit']}")

        if self._chk_ml.isChecked():
            try:
                conn = sqlite3.connect(DB_PATH)
                ml_df = pd.read_sql_query(
                    "SELECT model_name, metric_name, metric_value, run_at "
                    "FROM ml_results ORDER BY run_at DESC LIMIT 20", conn)
                conn.close()
                if not ml_df.empty:
                    lines.append("\n  ML RESULTS")
                    lines.append("-" * 50)
                    for _, row in ml_df.iterrows():
                        lines.append(f"  [{row['model_name']}]  "
                                     f"{row['metric_name']} = {row['metric_value']:.4f}")
            except Exception:
                pass

        if not hist_df.empty and self._chk_history.isChecked():
            lines.append("\n  PROCESSING HISTORY (last 10)")
            lines.append("-" * 50)
            for _, row in hist_df.head(10).iterrows():
                ts = row["timestamp"][11:19] if len(str(row["timestamp"])) > 19 else row["timestamp"]
                lines.append(f"  [{ts}]  {row['action']}  —  {row['details']}")

        lines.append("\n" + "=" * 60)
        self._preview.setPlainText("\n".join(lines))

    def _export_csv(self):
        params_df = get_all_parameters()
        if params_df.empty:
            self._status.setText("⚠  No parameters extracted yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save CSV", "rf_parameters.csv", "CSV (*.csv)")
        if path:
            params_df.to_csv(path, index=False)
            self._status.setText(f"✓  CSV saved: {path}")
            log_history("Export CSV", path)

    def _export_excel(self):
        params_df = get_all_parameters()
        if params_df.empty:
            self._status.setText("⚠  No parameters extracted yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Excel", "rf_analysis.xlsx", "Excel (*.xlsx)")
        if path:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                params_df.to_excel(writer, sheet_name="RF Parameters", index=False)
                hist_df = get_history()
                if not hist_df.empty:
                    hist_df.to_excel(writer, sheet_name="History", index=False)
                try:
                    conn = sqlite3.connect(DB_PATH)
                    ml_df = pd.read_sql_query("SELECT * FROM ml_results", conn)
                    conn.close()
                    if not ml_df.empty:
                        ml_df.to_excel(writer, sheet_name="ML Results", index=False)
                except Exception:
                    pass
            self._status.setText(f"✓  Excel saved: {path}")
            log_history("Export Excel", path)

    def _export_pdf(self):
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.lib import colors
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table,
                TableStyle, Image as RLImage, HRFlowable
            )
        except ImportError:
            self._status.setText("⚠  ReportLab not installed: pip install reportlab")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF Report", "rf_report.pdf", "PDF (*.pdf)")
        if not path:
            return

        self._progress.setVisible(True)
        self._progress.setValue(10)

        doc  = SimpleDocTemplate(path, pagesize=A4,
                                  leftMargin=2*cm, rightMargin=2*cm,
                                  topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()

        DARK  = colors.HexColor("#0D1117")
        BLUE  = colors.HexColor("#58A6FF")
        LIGHT = colors.HexColor("#C9D1D9")
        GREY  = colors.HexColor("#484F58")

        title_style = ParagraphStyle("Title", parent=styles["Title"],
            fontName="Helvetica-Bold", fontSize=20, textColor=BLUE, spaceAfter=4)
        h2_style = ParagraphStyle("H2", parent=styles["Heading2"],
            fontName="Helvetica-Bold", fontSize=13, textColor=LIGHT, spaceAfter=6)
        body_style = ParagraphStyle("Body", parent=styles["Normal"],
            fontName="Helvetica", fontSize=10, textColor=GREY, spaceAfter=4)

        story = []
        story.append(Paragraph("RF Intelligence Platform", title_style))
        story.append(Paragraph("Antenna Measurement Analysis Report", h2_style))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y  %H:%M:%S')}",
            body_style))
        story.append(HRFlowable(width="100%", color=BLUE, thickness=1, spaceAfter=12))
        self._progress.setValue(20)

        # Parameters table
        params_df = get_all_parameters()
        if not params_df.empty and self._chk_params.isChecked():
            story.append(Paragraph("RF Parameter Extraction Results", h2_style))
            tdata = [["Filename", "Data Type", "Parameter", "Value", "Unit"]]
            for _, row in params_df.iterrows():
                tdata.append([
                    str(row["filename"])[:28],
                    str(row["data_type"]),
                    str(row["param_name"]),
                    f"{row['param_value']:.4f}" if row["param_value"] is not None else "—",
                    str(row["param_unit"]),
                ])
            tbl = Table(tdata, colWidths=[4.5*cm, 2.5*cm, 5*cm, 2.5*cm, 2*cm])
            tbl.setStyle(TableStyle([
                ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#1F6FEB")),
                ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
                ("FONTNAME",    (0, 0), (-1, 0),  "Helvetica-Bold"),
                ("FONTSIZE",    (0, 0), (-1, 0),  9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                    [colors.HexColor("#161B22"), colors.HexColor("#0D1117")]),
                ("TEXTCOLOR",   (0, 1), (-1, -1),  GREY),
                ("FONTSIZE",    (0, 1), (-1, -1),  8),
                ("GRID",        (0, 0), (-1, -1),  0.3, colors.HexColor("#21262D")),
                ("ALIGN",       (3, 0), (3, -1),   "CENTER"),
                ("VALIGN",      (0, 0), (-1, -1),  "MIDDLE"),
                ("ROWHEIGHT",   (0, 0), (-1, -1),  16),
            ]))
            story.append(tbl)
            story.append(Spacer(1, 0.5*cm))
        self._progress.setValue(50)

        # Plots — generate inline
        if self._chk_plots.isChecked():
            story.append(Paragraph("Visualisation", h2_style))
            s11_recs = [r for r in self.file_records
                        if r["dtype"] == "S11" and "data" in r]
            if s11_recs:
                buf = io.BytesIO()
                with plt.rc_context(MPL_STYLE):
                    fig, axes = plt.subplots(1, min(3, len(s11_recs)),
                                              figsize=(14, 3.5))
                    if len(s11_recs) == 1:
                        axes = [axes]
                    for ax, rec in zip(axes, s11_recs[:3]):
                        df = rec.get("data_preprocessed", rec["data"])
                        ax.plot(df["Freq_GHz"], df["S11_dB"],
                                color="#58A6FF", lw=1.5)
                        ax.axhline(-10, color="#F85149", ls="--", lw=0.8)
                        ax.set_title(rec["filename"][:20], fontsize=8)
                        ax.set_xlabel("GHz", fontsize=8)
                        ax.set_ylabel("dB", fontsize=8)
                fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                            facecolor="#161B22")
                plt.close(fig)
                buf.seek(0)
                story.append(RLImage(buf, width=16*cm, height=5*cm))
                story.append(Spacer(1, 0.3*cm))
        self._progress.setValue(75)

        # ML results
        if self._chk_ml.isChecked():
            try:
                conn = sqlite3.connect(DB_PATH)
                ml_df = pd.read_sql_query(
                    "SELECT model_name, metric_name, metric_value FROM ml_results "
                    "ORDER BY run_at DESC LIMIT 20", conn)
                conn.close()
                if not ml_df.empty:
                    story.append(Paragraph("Machine Learning Results", h2_style))
                    ml_data = [["Model", "Metric", "Value"]]
                    for _, row in ml_df.iterrows():
                        ml_data.append([row["model_name"], row["metric_name"],
                                        f"{row['metric_value']:.4f}"])
                    tbl2 = Table(ml_data, colWidths=[6*cm, 6*cm, 4.5*cm])
                    tbl2.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F6FEB")),
                        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
                        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE",   (0, 0), (-1, -1), 9),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                            [colors.HexColor("#161B22"), colors.HexColor("#0D1117")]),
                        ("TEXTCOLOR", (0, 1), (-1, -1), GREY),
                        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#21262D")),
                        ("ALIGN", (2, 0), (2, -1), "CENTER"),
                        ("ROWHEIGHT", (0, 0), (-1, -1), 16),
                    ]))
                    story.append(tbl2)
            except Exception:
                pass
        self._progress.setValue(90)

        doc.build(story)
        self._progress.setValue(100)
        self._progress.setVisible(False)
        self._status.setText(f"✓  PDF report saved: {path}")
        log_history("Export PDF", path)
