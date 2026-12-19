"""Locations for a user-owned copy of the Real-IAD experiment."""
import os
from pathlib import Path

R = Path(os.environ["REAL_IAD_WORK_DIR"]).resolve()
OUT = R / "results"
RAW = R / "input"
