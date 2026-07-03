"""
RF Intelligence Platform — Insights Tab
=========================================
Shows deep AI-generated engineering conclusions per file.
Each finding has severity (PASS/WARNING/FAIL/INFO) + recommendation.
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QFrame, QScrollArea, QSizePolicy, QGridLayout
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor

from core.insights_engine import run_full_analysis
from core.engine import log_history


# Severity → color mapping
SEV_STYLE = {
    "PASS":    ("tag_green",  "✅", "#3FB950"),
    "WARNING": ("tag_yellow", "⚠️", "#D29922"),
    "FAIL":    ("tag_red",    "❌", "#F85149"),
    "INFO":    ("tag_blue",   "ℹ️", "#58A6FF"),
    "UNKNOWN": ("tag_blue",   "❓", "#8B949E"),
}

CLASS_STYLE = {
    "PASS":    ("#196C2E", "#3FB950"),
    "WARNING": ("#3D2E00", "#D29922"),
    "FAIL":    ("#3D1F1F", "#F85149"),
    "UNKNOWN": ("#21262D", "#8B949E"),
}


class InsightsTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []
        self._build_ui()

    def set_files(self, records):
        self.file_records = records
        self._refresh_selector()

    # ─────────────────────────────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(16)

        # ── Top controls ──────────────────────────────────────
        ctrl = QHBoxLayout()
        ctrl.setSpacing(12)

        file_lbl = QLabel("File:")
        file_lbl.setObjectName("muted")
        ctrl.addWidget(file_lbl)

        self._file_combo = QComboBox()
        self._file_combo.setMinimumWidth(360)
        ctrl.addWidget(self._file_combo)

        analyse_btn = QPushButton("🔍  Run Deep Analysis")
        analyse_btn.setObjectName("btn_primary")
        analyse_btn.clicked.connect(self._run_analysis)
        ctrl.addWidget(analyse_btn)

        analyse_all_btn = QPushButton("⚡  Analyse All Files")
        analyse_all_btn.setObjectName("btn_secondary")
        analyse_all_btn.clicked.connect(self._run_all)
        ctrl.addWidget(analyse_all_btn)

        ctrl.addStretch()
        root.addLayout(ctrl)

        # ── Score + classification banner ─────────────────────
        self._banner = QFrame()
        self._banner.setObjectName("card")
        self._banner.setMinimumHeight(100)
        self._banner.setMaximumHeight(16777215)
        banner_lay = QHBoxLayout(self._banner)
        banner_lay.setContentsMargins(20, 12, 20, 12)
        banner_lay.setSpacing(24)

        # Score circle
        self._score_lbl = QLabel("—")
        self._score_lbl.setStyleSheet(
            "color:#58A6FF;font-size:36px;font-weight:700;"
            "font-family:Consolas,monospace;min-width:60px;")
        self._score_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        banner_lay.addWidget(self._score_lbl)

        sep = QFrame()
        sep.setFixedWidth(1)
        sep.setObjectName("divider_line")
        banner_lay.addWidget(sep)

        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self._class_lbl = QLabel("Run analysis to see classification")
        self._class_lbl.setStyleSheet(
            "color:#C9D1D9;font-size:16px;font-weight:700;")
        self._class_lbl.setWordWrap(True)
        self._summary_lbl = QLabel("")
        self._summary_lbl.setObjectName("muted")
        self._summary_lbl.setWordWrap(True)
        info_col.addWidget(self._class_lbl)
        info_col.addWidget(self._summary_lbl)
        info_col.addStretch(1)
        banner_lay.addLayout(info_col, 1)

        # Pass/Warn/Fail counters
        for attr, label, color in [
            ("_n_pass", "PASS", "#3FB950"),
            ("_n_warn", "WARN", "#D29922"),
            ("_n_fail", "FAIL", "#F85149"),
        ]:
            col = QVBoxLayout()
            col.setSpacing(1)
            v = QLabel("0")
            v.setStyleSheet(
                f"color:{color};font-size:24px;font-weight:700;"
                "font-family:Consolas,monospace;")
            v.setAlignment(Qt.AlignmentFlag.AlignCenter)
            l = QLabel(label)
            l.setStyleSheet(f"color:{color};font-size:10px;font-weight:600;")
            l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(v)
            col.addWidget(l)
            banner_lay.addLayout(col)
            setattr(self, attr, v)

        root.addWidget(self._banner)

        # ── Findings scroll area ──────────────────────────────
        findings_lbl = QLabel("FINDINGS & RECOMMENDATIONS")
        findings_lbl.setObjectName("card_title")
        root.addWidget(findings_lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("scroll_area")

        self._findings_widget = QWidget()
        self._findings_layout = QVBoxLayout(self._findings_widget)
        self._findings_layout.setContentsMargins(0, 0, 0, 0)
        self._findings_layout.setSpacing(8)
        self._findings_layout.addWidget(self._placeholder(
            "Select a file and click 'Run Deep Analysis'"))
        scroll.setWidget(self._findings_widget)
        root.addWidget(scroll, 1)

    # ─────────────────────────────────────────────────────────
    def _placeholder(self, text):
        lbl = QLabel(text)
        lbl.setObjectName("muted_small")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return lbl

    def _refresh_selector(self):
        self._file_combo.clear()
        for r in self.file_records:
            if not r.get("error"):
                self._file_combo.addItem(
                    f"{r['filename']}  [{r['dtype']}]")

    def _current_record(self):
        idx   = self._file_combo.currentIndex()
        valid = [r for r in self.file_records if not r.get("error")]
        return valid[idx] if 0 <= idx < len(valid) else None

    def _run_analysis(self):
        rec = self._current_record()
        if rec is None:
            return
        result = run_full_analysis(rec)
        self._display_result(result)
        log_history("Insights Analysis", f"{rec['filename']} → {result['classification']}")

    def _run_all(self):
        """Run analysis on all files and show combined summary."""
        self._clear_findings()
        all_results = []
        for rec in self.file_records:
            if not rec.get("error"):
                result = run_full_analysis(rec)
                all_results.append(result)
                log_history("Insights Analysis",
                            f"{rec['filename']} → {result['classification']}")

        if not all_results:
            self._findings_layout.addWidget(
                self._placeholder("No files loaded."))
            return

        # Summary header
        n_pass = sum(1 for r in all_results if r["classification"] == "PASS")
        n_warn = sum(1 for r in all_results if r["classification"] == "WARNING")
        n_fail = sum(1 for r in all_results if r["classification"] == "FAIL")
        total  = len(all_results)

        hdr = QFrame()
        hdr.setObjectName("insight_box")
        hdr_lay = QVBoxLayout(hdr)
        hdr_lay.setContentsMargins(16, 12, 16, 12)
        hdr_lay.addWidget(QLabel(
            f"<b style='color:#E6EDF3;font-size:14px;'>"
            f"Batch Analysis — {total} files</b>"))
        hdr_lay.addWidget(QLabel(
            f"<span style='color:#3FB950;'>✅ PASS: {n_pass}</span>  "
            f"<span style='color:#D29922;'>⚠️ WARNING: {n_warn}</span>  "
            f"<span style='color:#F85149;'>❌ FAIL: {n_fail}</span>"))
        self._findings_layout.addWidget(hdr)

        # Show each file result
        for result in all_results:
            self._add_file_section(result)

        # Update banner with totals
        avg_score = sum(r["score"] for r in all_results) // total
        self._score_lbl.setText(str(avg_score))
        self._class_lbl.setText(f"Batch: {total} files analysed")
        self._summary_lbl.setText(
            f"Pass: {n_pass}  Warning: {n_warn}  Fail: {n_fail}")
        self._n_pass.setText(str(sum(r["n_pass"] for r in all_results)))
        self._n_warn.setText(str(sum(r["n_warning"] for r in all_results)))
        self._n_fail.setText(str(sum(r["n_fail"] for r in all_results)))

    def _display_result(self, result):
        """Display analysis result for a single file."""
        self._clear_findings()

        # Update banner
        score = result["score"]
        cls   = result["classification"]
        bg, fg = CLASS_STYLE.get(cls, CLASS_STYLE["UNKNOWN"])
        self._score_lbl.setText(str(score))
        self._score_lbl.setStyleSheet(
            f"color:{fg};font-size:36px;font-weight:700;"
            "font-family:Consolas,monospace;min-width:60px;")
        self._class_lbl.setText(
            f"{cls}  —  {result['filename']}")
        self._class_lbl.setStyleSheet(
            f"color:{fg};font-size:16px;font-weight:700;")
        self._summary_lbl.setText(result["summary"])
        self._n_pass.setText(str(result["n_pass"]))
        self._n_warn.setText(str(result["n_warning"]))
        self._n_fail.setText(str(result["n_fail"]))

        # Classification detail
        cd = result.get("classification_detail", {})
        if cd:
            det_frame = QFrame()
            det_frame.setObjectName("card")
            det_frame.setMinimumHeight(86)
            det_frame.setMaximumHeight(16777215)
            det_lay = QVBoxLayout(det_frame)
            det_lay.setContentsMargins(16, 10, 16, 10)
            det_lay.setSpacing(6)
            label_w = QLabel(
                f"Auto-Classification: <b>{cd.get('label','?')}</b>  "
                f"Confidence: <b>{cd.get('confidence',0)}%</b>")
            label_w.setObjectName("muted")
            label_w.setWordWrap(True)
            det_lay.addWidget(label_w)
            reasons = "  ·  ".join(cd.get("reasons", []))
            r_lbl = QLabel(reasons)
            r_lbl.setObjectName("muted_small")
            r_lbl.setWordWrap(True)
            det_lay.addWidget(r_lbl)
            self._findings_layout.addWidget(det_frame)

        # Individual findings
        for finding in result["findings"]:
            self._findings_layout.addWidget(self._make_finding_card(finding))

        self._findings_layout.addStretch()

    def _add_file_section(self, result):
        """Add a collapsible section for one file in batch mode."""
        cls = result["classification"]
        _, icon, color = SEV_STYLE.get(cls, SEV_STYLE["UNKNOWN"])

        hdr = QFrame()
        hdr.setObjectName("card")
        hdr.setMinimumHeight(64)
        hdr.setMaximumHeight(16777215)
        hdr_lay = QHBoxLayout(hdr)
        hdr_lay.setContentsMargins(14, 8, 14, 8)

        icon_lbl = QLabel(icon)
        icon_lbl.setFixedWidth(24)
        hdr_lay.addWidget(icon_lbl)

        name_lbl = QLabel(f"<b>{result['filename']}</b>  [{result['dtype']}]")
        name_lbl.setStyleSheet(f"color:{color};font-size:13px;")
        name_lbl.setWordWrap(True)
        hdr_lay.addWidget(name_lbl, 1)

        score_lbl = QLabel(f"Score: {result['score']}/100")
        score_lbl.setStyleSheet(f"color:{color};font-size:13px;font-weight:600;")
        hdr_lay.addWidget(score_lbl)

        counts = (f"✅{result['n_pass']}  "
                  f"⚠️{result['n_warning']}  "
                  f"❌{result['n_fail']}")
        cnt_lbl = QLabel(counts)
        cnt_lbl.setObjectName("muted_small")
        hdr_lay.addWidget(cnt_lbl)

        self._findings_layout.addWidget(hdr)

        # Show all findings for this file
        for finding in result["findings"]:
            self._findings_layout.addWidget(self._make_finding_card(finding))

    def _make_finding_card(self, finding):
        """Create a single finding card widget."""
        sev = finding["severity"]
        _, icon, color = SEV_STYLE.get(sev, SEV_STYLE["INFO"])

        frame = QFrame()
        frame.setObjectName("card")
        frame.setMinimumHeight(148)
        frame.setMaximumHeight(16777215)
        frame.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        lay = QVBoxLayout(frame)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(6)

        # Top row: icon + category + severity badge
        top = QHBoxLayout()
        top.setSpacing(10)

        icon_lbl = QLabel(icon)
        icon_lbl.setFixedWidth(20)
        top.addWidget(icon_lbl)

        cat_lbl = QLabel(finding["category"].upper())
        cat_lbl.setStyleSheet(
            f"color:{color};font-size:11px;font-weight:700;letter-spacing:0.8px;")
        top.addWidget(cat_lbl)
        top.addStretch()

        badge = QLabel(sev)
        badge.setObjectName(SEV_STYLE.get(sev, ("tag_blue",))[0])
        badge.setFixedHeight(20)
        top.addWidget(badge)
        lay.addLayout(top)

        # Message
        msg_lbl = QLabel(finding["message"])
        msg_lbl.setObjectName("muted")
        msg_lbl.setWordWrap(True)
        lay.addWidget(msg_lbl)

        # Recommendation
        if finding.get("recommendation"):
            rec_lbl = QLabel(f"💡 Recommendation: {finding['recommendation']}")
            rec_lbl.setStyleSheet(
                "color:#D29922;font-size:12px;font-style:italic;line-height:1.5;")
            rec_lbl.setWordWrap(True)
            rec_lbl.setMinimumHeight(30)
            lay.addWidget(rec_lbl)

        return frame

    def _clear_findings(self):
        while self._findings_layout.count():
            item = self._findings_layout.takeAt(0)
            w = item.widget()
            if w:
                w.setParent(None)
                w.deleteLater()
