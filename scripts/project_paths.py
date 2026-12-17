"""Separate rerun outputs from the reference results and shared raw data."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('XG_RUN_DIR', PROJECT)).resolve()
RESULTS = ROOT / 'results'
