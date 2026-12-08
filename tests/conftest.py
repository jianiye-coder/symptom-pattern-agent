import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SPA_LLM_MODE", "mock")
os.environ.setdefault("SPA_RESEARCH_MODE", "offline")  # tests never touch PubMed / Semantic Scholar
