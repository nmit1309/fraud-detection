import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def run_cfg():
    from config import load_config
    cfg = load_config(ROOT / "configs" / "e1.yaml")["run"]
    return {**cfg, "alpha": 1.0, "variant": "min20", "seed": 0, "n_bootstrap": 20}
