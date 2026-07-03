"""
RF Intelligence Platform — Preprocessing Tab
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QCheckBox, QComboBox, QFrame, QTableWidget, QTableWidgetItem,
    QGroupBox, QHeaderView, QSizePolicy, QScrollArea
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor

from core.engine import preprocess, log_history


class PreprocessingTab(QWidget):
    def __init__(self):
        super().__init__()
        self.file_records = []
        self._build_ui()

    def set_files(self, records):
        self.file_records = records
        self._update_file_list()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(20)

        top = QHBoxLayout()
        top.setSpacing(16)

        # ── Left: Controls ────────────────────────────────────
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("card")
        ctrl_frame.setFixedWidth(260)
        ctrl_lay = QVBoxLayout(ctrl_frame)
        ctrl_lay.setContentsMargins(16, 16, 16, 16)
        ctrl_lay.setSpacing(14)

        c_lbl = QLabel("PIPELINE OPTIONS")
        c_lbl.setObjectName("card_title")
        ctrl_lay.addWidget(c_lbl)

        self._chk_missing   = QCheckBox("Handle Missing Values")
        self._chk_dupes     = QCheckBox("Remove Duplicates")
        self._chk_outliers  = QCheckBox("Remove Outliers (IQR ×3)")
        self._chk_smooth    = QCheckBox("Apply SG Smoothing")

        for chk in [self._chk_missing, self._chk_dupes,
                    self._chk_outliers, self._chk_smooth]:
            chk.setChecked(True)
            chk.setObjectName("muted")
            ctrl_lay.addWidget(chk)

        ctrl_lay.addSpacing(8)
        norm_lbl = QLabel("NORMALIZATION")
        norm_lbl.setObjectName("card_title")
        ctrl_lay.addWidget(norm_lbl)

        self._norm_combo = QComboBox()
        self._norm_combo.addItems(["None", "Min-Max Scaling", "Standard Scaling (Z-score)"])
        ctrl_lay.addWidget(self._norm_combo)

        ctrl_lay.addSpacing(16)
        run_btn = QPushButton("▶  Run Preprocessing")
        run_btn.setObjectName("btn_primary")
        run_btn.clicked.connect(self._run_preprocessing)
        ctrl_lay.addWidget(run_btn)

        ctrl_lay.addStretch()
        top.addWidget(ctrl_frame)

        # ── Right: File list + results ─────────────────────────
        right = QVBoxLayout()
        right.setSpacing(12)

        sel_lbl = QLabel("FILES TO PROCESS")
        sel_lbl.setObjectName("card_title")
        right.addWidget(sel_lbl)

        self._file_table = QTableWidget()
        self._file_table.setColumnCount(5)
        self._file_table.setHorizontalHeaderLabels([
            "Filename", "Type", "Points Before", "Points After", "Status"
        ])
        self._file_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch)
        for i in [1, 2, 3, 4]:
            self._file_table.horizontalHeader().setSectionResizeMode(
                i, QHeaderView.ResizeMode.ResizeToContents)
        self._file_table.setAlternatingRowColors(True)
        self._file_table.verticalHeader().setVisible(False)
        self._file_table.setMinimumHeight(220)
        right.addWidget(self._file_table)

        top.addLayout(right, 1)
        root.addLayout(top)

        # ── Summary box ───────────────────────────────────────
        sum_lbl = QLabel("PREPROCESSING SUMMARY")
        sum_lbl.setObjectName("card_title")
        root.addWidget(sum_lbl)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(260)
        scroll.setObjectName("scroll_area")

        self._summary_widget = QWidget()
        self._summary_layout = QVBoxLayout(self._summary_widget)
        self._summary_layout.setContentsMargins(0, 0, 0, 0)
        self._summary_layout.setSpacing(6)
        self._summary_layout.addWidget(
            self._summary_placeholder("Run preprocessing to see the report here."))
        scroll.setWidget(self._summary_widget)
        root.addWidget(scroll)

    def _summary_placeholder(self, text):
        lbl = QLabel(text)
        lbl.setObjectName("muted_small")
        return lbl

    def _update_file_list(self):
        self._file_table.setRowCount(0)
        for record in self.file_records:
            if record.get("error") or "data" not in record:
                continue
            row = self._file_table.rowCount()
            self._file_table.insertRow(row)
            self._file_table.setItem(row, 0, QTableWidgetItem(record["filename"]))
            self._file_table.setItem(row, 1, QTableWidgetItem(record["dtype"]))
            self._file_table.setItem(row, 2, QTableWidgetItem(str(len(record["data"]))))
            self._file_table.setItem(row, 3, QTableWidgetItem("—"))
            self._file_table.setItem(row, 4, QTableWidgetItem("Pending"))

    def _run_preprocessing(self):
        norm_map = {
            "None": None,
            "Min-Max Scaling": "minmax",
            "Standard Scaling (Z-score)": "standard",
        }
        norm = norm_map[self._norm_combo.currentText()]

        # Clear old summary
        while self._summary_layout.count():
            w = self._summary_layout.takeAt(0).widget()
            if w:
                w.deleteLater()

        processed = 0
        for row, record in enumerate(self.file_records):
            if record.get("error") or "data" not in record:
                continue

            df = record["data"].copy()
            df_out, report = preprocess(
                df,
                remove_duplicates=self._chk_dupes.isChecked(),
                handle_missing=self._chk_missing.isChecked(),
                remove_outliers=self._chk_outliers.isChecked(),
                smooth=self._chk_smooth.isChecked(),
                normalize=norm,
            )
            record["data_preprocessed"] = df_out

            # Update table
            self._file_table.setItem(row, 3, QTableWidgetItem(str(report["rows_after"])))
            diff = report["rows_before"] - report["rows_after"]
            status = f"✓  −{diff} rows" if diff >= 0 else "✓ Done"
            s_item = QTableWidgetItem(status)
            s_item.setForeground(QColor("#3FB950"))
            self._file_table.setItem(row, 4, s_item)

            # Summary card
            self._add_summary_card(record["filename"], record["dtype"], report)
            log_history("Preprocessing", f"{record['filename']} → {report}")
            processed += 1

        if processed == 0:
            self._summary_layout.addWidget(
                self._summary_placeholder(
                    "No 1D/2D files to preprocess. "
                    "(3D AllFreq files use matrix operations — preprocessing not applicable.)"))

    def _add_summary_card(self, filename, dtype, report):
        frame = QFrame()
        frame.setObjectName("card")
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(14, 10, 14, 10)
        lay.setSpacing(24)

        name_lbl = QLabel(filename)
        name_lbl.setObjectName("h4")
        lay.addWidget(name_lbl)

        stats = [
            ("Rows Before", report.get("rows_before", "—")),
            ("Rows After",  report.get("rows_after",  "—")),
            ("Missing Filled", report.get("missing_filled", 0)),
            ("Duplicates Removed", report.get("duplicates_removed", 0)),
            ("Outliers Removed", report.get("outliers_removed", 0)),
            ("Smoothing", report.get("smoothing", "Off")),
            ("Normalization", report.get("normalization", "None")),
        ]
        for label, val in stats:
            col = QVBoxLayout()
            col.setSpacing(2)
            v = QLabel(str(val))
            v.setObjectName("info_text")
            v.setAlignment(Qt.AlignmentFlag.AlignCenter)
            l = QLabel(label)
            l.setObjectName("muted_small")
            l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(v); col.addWidget(l)
            lay.addLayout(col)

        lay.addStretch()
        self._summary_layout.addWidget(frame)
