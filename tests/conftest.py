"""Every test runs offline and isolated: fake embeddings, temp vector DB, temp SQLite
database and log folder, a temp knowledge-base folder copy, MCP disabled."""

import shutil
from pathlib import Path

import pytest
from tests.hashing_embeddings import HashingEmbeddings

ROOT = Path(__file__).resolve().parent.parent


def pytest_configure(config):
    """Runs before test modules import the app: keep logs and data out of the project folder."""
    import os
    import tempfile

    tmp = tempfile.mkdtemp(prefix="advisor-tests-")
    os.environ.setdefault("LOG_DIR", os.path.join(tmp, "logs"))
    os.environ.setdefault("DATA_DIR", os.path.join(tmp, "data"))


@pytest.fixture(autouse=True)
def offline_vectorstore(tmp_path, monkeypatch):
    from advisor import keys, knowledge

    s = knowledge.settings          # the shared Settings object every module imported
    for name, value in {
        "vectorstore_dir": tmp_path / "vs",
        "data_dir": tmp_path / "data",
        "log_dir": tmp_path / "logs",
        "min_relevance": 0.0,       # test embeddings are not calibrated like the real model
        "mcp_enabled": False,
        "kb_auto_sync": False,
        "app_secret_key": "",
    }.items():
        object.__setattr__(s, name, value)
    knowledge.get_vectorstore.cache_clear()
    keys._fernet.cache_clear()
    monkeypatch.setattr(knowledge, "get_embeddings", lambda: HashingEmbeddings())
    yield
    knowledge.get_vectorstore.cache_clear()
    keys._fernet.cache_clear()


@pytest.fixture
def kb_copy(tmp_path):
    """A writable copy of knowledge_base/ (for sync tests that add/delete files)."""
    from advisor import knowledge

    dst = tmp_path / "kb"
    shutil.copytree(ROOT / "knowledge_base", dst)
    original = knowledge.settings.knowledge_base_dir
    object.__setattr__(knowledge.settings, "knowledge_base_dir", dst)
    yield dst
    object.__setattr__(knowledge.settings, "knowledge_base_dir", original)


@pytest.fixture
def user():
    from advisor import auth

    return auth.register("tester", "passw0rd123", "Tester")
