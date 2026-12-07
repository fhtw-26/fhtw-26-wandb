import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)


@pytest.fixture(scope="session")
def utilities():
    spec = importlib.util.spec_from_file_location("sprite_utilities", ROOT / "32-diffusion/utilities.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
