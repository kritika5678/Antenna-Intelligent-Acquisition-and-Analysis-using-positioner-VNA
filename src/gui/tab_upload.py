"""
RF Intelligence Platform — Data Upload Tab
"""

import os
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTableWidget, QTableWidgetItem, QFileDialog, QProgressBar,
    QFrame, QHeaderView, QAbstractItemView, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor

from core.engine import (
    load_file, extract_parameters, generate_insights,
    save_file_record, save_parameters, log_history, detect_data_type
)


TYPE_COLORS = {
    "S11":           "#58A6FF",
    "Gain":          "#3FB950",
    "S21":           "#D29922",
    "3D_AllFreq":    "#BC8CFF",
    "3D_SingleFreq": "#79C0FF",
    "Unknown":       "#484F58",
}


class LoadWorker(QThread):
    progress    = pyqtSignal(int, int)         # current, total
    file_loaded = pyqtSignal(dict)             # file record
    finished    = pyqtSignal()

    def __init__(self, paths):
        super().__init__()
        self.paths = paths

    def run(self):
        for i, path in enumerate(self.paths):
            record = load_file(path)
            self.file_loaded.emit(record)
            self.progress.emit(i + 1, len(self.paths))
        self.finished.emit()


class UploadTab(QWidget):
    files_updated = pyqtSignal(list)   # emits full file_records list

    def __init__(self):
        super().__init__()
        self.file_records = []
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(32, 8, 32, 32)
        root.setSpacing(16)

        # ── Drop zone / buttons ───────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        b1 = QPushButton("＋  Add Files")
        b1.setObjectName("btn_primary")
        b1.setToolTip("Select one or more CSV files")
        b1.clicked.connect(self._add_files)
        btn_row.addWidget(b1)

        b2 = QPushButton("📁  Add Folder")
        b2.setObjectName("btn_secondary")
        b2.setToolTip("Recursively load all CSV files from a folder")
        b2.clicked.connect(self._add_folder)
        btn_row.addWidget(b2)

        b3 = QPushButton("⚡  Extract All Parameters")
        b3.setObjectName("btn_success")
        b3.setToolTip("Run RF parameter extraction on all loaded files")
        b3.clicked.connect(self._extract_all)
        btn_row.addWidget(b3)

        btn_row.addStretch()

        b4 = QPushButton("🗑  Clear All")
        b4.setObjectName("btn_danger")
        b4.clicked.connect(self._clear_all)
        btn_row.addWidget(b4)

        root.addLayout(btn_row)

        # ── Progress ──────────────────────────────────────────
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        self._progress.setMaximumHeight(6)
        root.addWidget(self._progress)

        # ── Status label ──────────────────────────────────────
        self._status = QLabel("No files loaded.  Use the buttons above to import CSV files.")
        self._status.setObjectName("muted_small")
        root.addWidget(self._status)

        # ── File table ────────────────────────────────────────
        self._table = QTableWidget()
        self._table.setColumnCount(7)
        self._table.setHorizontalHeaderLabels([
            "Filename", "Type", "Points", "Load Time", "Status", "Parameters", "Insights"
        ])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        for i in [1, 2, 3, 4, 5]:
            self._table.horizontalHeader().setSectionResizeMode(
                i, QHeaderView.ResizeMode.ResizeToContents)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.setMinimumHeight(300)
        root.addWidget(self._table, 1)

        # ── Insights panel ────────────────────────────────────
        ins_lbl = QLabel("INSIGHTS")
        ins_lbl.setObjectName("card_title")
        root.addWidget(ins_lbl)

        self._insights = QLabel("Select a file and extract parameters to see AI-generated insights.")
        self._insights.setObjectName("insight_box")
        self._insights.setWordWrap(True)
        self._insights.setMinimumHeight(80)
        root.addWidget(self._insights)

        # Connect table selection
        self._table.selectionModel().selectionChanged.connect(self._show_insights)

    # ── Slots ─────────────────────────────────────────────────

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select CSV Files", "",
            "CSV Files (*.csv);;All Files (*)")
        if paths:
            self._load_paths(paths)

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            paths = []
            for root_dir, _, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith(".csv"):
                        paths.append(os.path.join(root_dir, f))
            if paths:
                self._load_paths(paths)
            else:
                self._status.setText("No CSV files found in selected folder.")

    def _load_paths(self, paths):
        self._progress.setVisible(True)
        self._progress.setMaximum(len(paths))
        self._progress.setValue(0)
        self._status.setText(f"Loading {len(paths)} file(s)...")

        self._worker = LoadWorker(paths)
        self._worker.progress.connect(lambda c, t: self._progress.setValue(c))
        self._worker.file_loaded.connect(self._on_file_loaded)
        self._worker.finished.connect(self._on_load_done)
        self._worker.start()

    def _on_file_loaded(self, record):
        self.file_records.append(record)
        row = self._table.rowCount()
        self._table.insertRow(row)

        fname = record["filename"]
        dtype = record["dtype"]
        n_pts = record.get("n_points", 0)
        t_ms  = round(record.get("load_time", 0) * 1000, 1)
        err   = record.get("error")

        # Col 0: filename
        self._table.setItem(row, 0, QTableWidgetItem(fname))

        # Col 1: type badge
        t_item = QTableWidgetItem(dtype)
        t_item.setForeground(QColor(TYPE_COLORS.get(dtype, "#888")))
        self._table.setItem(row, 1, t_item)

        # Col 2: points
        self._table.setItem(row, 2, QTableWidgetItem(str(n_pts)))

        # Col 3: load time
        self._table.setItem(row, 3, QTableWidgetItem(f"{t_ms} ms"))

        # Col 4: status
        status = "✓ OK" if not err else "✗ Error"
        s_item = QTableWidgetItem(status)
        s_item.setForeground(QColor("#3FB950" if not err else "#F85149"))
        self._table.setItem(row, 4, s_item)

        # Col 5: params (empty until extracted)
        self._table.setItem(row, 5, QTableWidgetItem("—"))

        # Col 6: insights
        self._table.setItem(row, 6, QTableWidgetItem("Extract parameters first"))

        # Save to DB
        if not err:
            fid = save_file_record(fname, record["filepath"], dtype, n_pts)
            record["db_id"] = fid
            log_history("File loaded", f"{fname} ({dtype})")

    def _on_load_done(self):
        self._progress.setVisible(False)
        n = len(self.file_records)
        self._status.setText(
            f"✓  {n} file(s) loaded  ·  "
            f"{sum(1 for r in self.file_records if not r.get('error'))} successful  ·  "
            f"{sum(1 for r in self.file_records if r.get('error'))} errors"
        )
        self.files_updated.emit(self.file_records)

    def _extract_all(self):
        if not self.file_records:
            self._status.setText("No files loaded yet.")
            return

        extracted = 0
        for row, record in enumerate(self.file_records):
            if record.get("error"):
                continue
            params = extract_parameters(record)
            if params:
                record["params"] = params
                if "db_id" in record:
                    save_parameters(record["db_id"], params)
                    log_history("Parameters extracted",
                                f"{record['filename']} → {len(params)} params")

                # Update table
                param_strs = [f"{k.replace('_',' ')}={v}" for k, (v, u) in list(params.items())[:3]]
                self._table.setItem(row, 5, QTableWidgetItem(", ".join(param_strs)))

                # Generate insights
                insights = generate_insights(record, params)
                record["insights"] = insights
                self._table.setItem(row, 6, QTableWidgetItem(insights[0] if insights else ""))
                extracted += 1

        self._status.setText(f"✓  Parameters extracted for {extracted} file(s).")
        self.files_updated.emit(self.file_records)

    def _clear_all(self):
        self.file_records.clear()
        self._table.setRowCount(0)
        self._insights.setText("No files loaded.")
        self._status.setText("All files cleared.")

    def _show_insights(self):
        rows = self._table.selectionModel().selectedRows()
        if not rows:
            return
        row = rows[0].row()
        if row < len(self.file_records):
            record = self.file_records[row]
            insights = record.get("insights", [])
            if insights:
                self._insights.setText("\n".join(insights))
            else:
                self._insights.setText(
                    f"File: {record['filename']}\n"
                    f"Type: {record['dtype']}  ·  Points: {record.get('n_points',0)}\n"
                    "Click 'Extract All Parameters' to generate insights."
                )
