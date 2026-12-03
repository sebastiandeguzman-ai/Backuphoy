"""Central place for paths and settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # config.py is in src/

DATASETS_DIR = PROJECT_ROOT / "datasets"
RAW_DIR = DATASETS_DIR                     # folder holding the FLEMMS PUF *.CSV files
CLEAN_DIR = PROJECT_ROOT / "outputs" / "clean"

FLEMMS_2019_XLSX = DATASETS_DIR / "2019 FLEMMS.xlsx"
FLEMMS_2024_XLSX = DATASETS_DIR / "2024 FLEMMS.xlsx"

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"