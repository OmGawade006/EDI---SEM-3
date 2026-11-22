"""Make kaggle/*.py and the backend package importable for the tests."""

import sys
from pathlib import Path

KAGGLE = Path(__file__).resolve().parents[1]
BACKEND = KAGGLE.parent / "backend"
for p in (str(KAGGLE), str(BACKEND)):
    if p not in sys.path:
        sys.path.insert(0, p)
