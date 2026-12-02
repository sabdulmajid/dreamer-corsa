"""LibreCorsa adapter for the pinned native Dreamer environment API."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'vendor' / 'dreamerv3'))

