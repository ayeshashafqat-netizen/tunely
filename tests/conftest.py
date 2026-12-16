import pytest

from tunely.store import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNELY_HOME", str(tmp_path))
    s = Store(tmp_path / "tunely.db")
    yield s
    s.close()
