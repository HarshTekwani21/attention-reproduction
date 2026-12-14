"""Run this reproduction demo (equivalent to: python -m attention_reproduction)."""
import subprocess, sys
from pathlib import Path
subprocess.run([sys.executable, "-m", "attention_reproduction"], cwd=Path(__file__).resolve().parents[1], check=True)
