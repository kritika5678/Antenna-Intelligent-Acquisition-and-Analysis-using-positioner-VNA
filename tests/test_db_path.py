from src.gui.tab_dashboard import DB_PATH
import os

print(f"DB_PATH string: {DB_PATH}")
print(f"Normalized: {os.path.normpath(DB_PATH)}")
print(f"Exists: {os.path.exists(DB_PATH)}")
