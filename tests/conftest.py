import pytest

from mfp_agent.config import reset_config


@pytest.fixture(autouse=True)
def clean_config_cache():
    """Keep one test's configuration from leaking into the next."""
    reset_config()
    yield
    reset_config()
