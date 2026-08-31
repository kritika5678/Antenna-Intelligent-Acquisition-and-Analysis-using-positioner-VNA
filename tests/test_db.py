import sqlite3
import traceback

DB_PATH = "data/database/rf_data.db"
try:
    conn = sqlite3.connect(DB_PATH)
    n_files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    print(f"n_files: {n_files}")
    n_params = conn.execute("SELECT COUNT(*) FROM parameters").fetchone()[0]
    print(f"n_params: {n_params}")
    anom_row = conn.execute(
        "SELECT metric_value FROM ml_results WHERE model_name='Isolation Forest' "
        "AND metric_name='anomaly_pct' ORDER BY run_at DESC LIMIT 1"
    ).fetchone()
    print(f"anom_row: {anom_row}")
    n_hist = conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
    print(f"n_hist: {n_hist}")
    rows = conn.execute("SELECT data_type, COUNT(*) FROM files GROUP BY data_type").fetchall()
    print(f"rows: {rows}")
    hist = conn.execute("SELECT timestamp, action FROM history ORDER BY timestamp DESC LIMIT 8").fetchall()
    print(f"hist: {hist}")
    conn.close()
except Exception as e:
    traceback.print_exc()
