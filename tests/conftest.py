from pathlib import Path

import pytest

from config import Config


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def config_path():
    return str(
        ROOT / "DATA" / "Parameter Settings"
        / "S_N100" / "config_used.json"
    )


@pytest.fixture
def instance_path():
    return str(
        ROOT / "examples" / "deterministic"
        / "small_20c_2v_seed1.json"
    )


@pytest.fixture
def config(config_path):
    return Config(config_path)
