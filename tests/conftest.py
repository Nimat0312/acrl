import sys
from pathlib import Path

# Allow running `pytest` both from the repository root and from inside acrl/.
ACRL_ROOT = Path(__file__).resolve().parents[1]
if str(ACRL_ROOT) not in sys.path:
    sys.path.insert(0, str(ACRL_ROOT))
