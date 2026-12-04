"""Central constants: seeds, paths, label scheme and external resource IDs."""
from pathlib import Path

SEED = 0

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"  # downloaded resources (git-ignored)
BUILD_DIR = DATA_DIR / "build"  # generated training data (git-ignored, published on HF)

# Graded label scheme, mirroring the toy data: good texts ~0.95, more errors -> lower score.
SCORE_GOOD = 0.95
SCORE_BY_ERRORS = {1: 0.45, 2: 0.25, 3: 0.10}  # 3 or more errors -> 0.10


def score_for(n_errors: int) -> float:
    return SCORE_GOOD if n_errors == 0 else SCORE_BY_ERRORS[min(n_errors, 3)]


# External resources (all published; see README for licenses and citations).
DALAJ_REPO = "sbx/superlim-2"  # DaLAJ-GED, Volodina et al. 2023
DALAJ_FILE = "dalaj-ged-superlim/{split}-00000-of-00001.parquet"
SCALA_REPO = "mteb/multilingual-scala-classification"  # ScaLA-sv, Nielsen 2023
SCALA_FILE = "Swedish/full_train-00000-of-00001.parquet"
WIKI_REPO = "wikimedia/wikipedia"
WIKI_FILE = "20231101.sv/train-00000-of-00005.parquet"
SALDO_URL = "https://svn.spraakbanken.gu.se/sb-arkiv/pub/lmf/saldom/saldom.xml"  # Borin et al. 2013

# Hub IDs of the published artefacts.
HF_MODEL_ID = "zombi170/swedish-grammaticality"
HF_DATASET_ID = "zombi170/swedish-grammaticality-data"
