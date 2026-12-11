import pytest

from hw4.data import resolve_data_dir


@pytest.fixture
def data_available():
    """Skip a test when the competition data folder is not present."""
    try:
        resolve_data_dir()
    except FileNotFoundError:
        pytest.skip("train.csv not available")
