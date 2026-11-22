"""Startup warm-up of the shared live model: opt-out via EDI_WARMUP_MODELS, never blocks, failures stay lazy."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.explainability import service as svc_mod
from app.main import create_app


def _settings(tmp_path) -> Settings:
    return Settings(_env_file=None, dataset_root=tmp_path / "missing", artifacts_dir=tmp_path / "a")


def test_warmup_enabled_parsing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("EDI_WARMUP_MODELS", raising=False)
    assert svc_mod.warmup_enabled() is True
    for v in ("0", "false", "No", "off"):
        monkeypatch.setenv("EDI_WARMUP_MODELS", v)
        assert svc_mod.warmup_enabled() is False
    monkeypatch.setenv("EDI_WARMUP_MODELS", "1")
    assert svc_mod.warmup_enabled() is True


def test_create_app_with_warmup_disabled_behaves_as_before(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EDI_WARMUP_MODELS", "0")
    import app.api.routes.explain as ex

    def _fail(state):
        raise AssertionError("explainer must not be created at startup when warm-up is disabled")

    monkeypatch.setattr(ex, "get_explainer", _fail)
    with TestClient(create_app(_settings(tmp_path))) as c:
        assert c.get("/api/v1/health").status_code == 200
        assert c.app.state.warmup_thread is None
        assert not hasattr(c.app.state.edi, "explainer")  # nothing was created eagerly
    assert "edi-model-warmup" not in [t.name for t in threading.enumerate()]


def test_warmup_failure_is_swallowed_and_stays_lazy(monkeypatch: pytest.MonkeyPatch):
    class Boom:
        _lock = threading.Lock()

        def unavailable_reason(self):
            return None

        def _ensure(self):
            raise RuntimeError("no weights")

    import app.api.routes.explain as ex
    monkeypatch.setenv("EDI_WARMUP_MODELS", "1")
    monkeypatch.setattr(ex, "get_explainer", lambda state: Boom())
    t = svc_mod.start_warmup(SimpleNamespace())
    assert t is not None
    t.join(5)
    assert not t.is_alive()  # thread ended without raising


def test_warmup_loads_model_once_under_lock(monkeypatch: pytest.MonkeyPatch):
    calls = []

    class Ok:
        _lock = threading.Lock()

        def unavailable_reason(self):
            return None

        def _ensure(self):
            assert self._lock.locked()
            calls.append(1)

    import app.api.routes.explain as ex
    monkeypatch.setenv("EDI_WARMUP_MODELS", "1")
    monkeypatch.setattr(ex, "get_explainer", lambda state: Ok())
    svc_mod.start_warmup(SimpleNamespace()).join(5)
    assert calls == [1]

