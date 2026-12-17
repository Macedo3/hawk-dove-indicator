"""Local configuration for the standalone sentiment classifier."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

COMUNICADOS_JSON = ROOT / "input" / "comunicados.json"
ANNOTATIONS_JSON = ROOT / "cache" / "sentence_annotations.json"
STRUCTURAL_ANALYSIS_JSON = ROOT / "cache" / "structural_analysis.json"
WEIGHTS_JSON = ROOT / "output" / "pesos_hawk_dove.json"
SCORES_JSON = ROOT / "output" / "scores_comunicados.json"
PLOT_PATH = ROOT / "output" / "hawk_dove_history.png"
FAISS_INDEX_PATH = ROOT / "output" / "faiss_index_copom"

MODEL = os.getenv("gpt-4o-mini")

API_KEY = os.getenv("API_KEY")
EMB_MODEL = os.getenv("EMB_MODEL", "text-embedding-3-small")
EMB_BASE_URL = os.getenv("EMB_BASE_URL", "").strip()