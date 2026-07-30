"""Shared fixtures.

Tests that need the model are marked ``model`` and skipped when the weights
are not present, so unit tests stay runnable in a bare checkout:

    pytest                      # everything available
    pytest -m "not model"       # skip anything needing weights
"""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "model: requires Kokoro weights (bundled or downloadable)")


def _weights_reachable() -> bool:
    if os.environ.get("TTS_SKIP_MODEL_TESTS"):
        return False
    from expressive_tts.config import settings

    if (settings.model_dir / settings.model_filename).exists():
        return True
    if (settings.cache_dir / settings.model_filename).exists():
        return True
    # Allow the download path only when explicitly opted into.
    return bool(os.environ.get("TTS_ALLOW_MODEL_DOWNLOAD"))


@pytest.fixture(scope="session")
def engine_ready() -> bool:
    if not _weights_reachable():
        pytest.skip("Kokoro weights unavailable; set TTS_ALLOW_MODEL_DOWNLOAD=1 "
                    "or run scripts/fetch_models.py")
    from expressive_tts.engine import engine

    engine.load()
    return True


@pytest.fixture(scope="session")
def pipeline(engine_ready):
    from expressive_tts.pipeline import shared_pipeline

    return shared_pipeline()


@pytest.fixture(scope="session")
def client(engine_ready):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client
