"""Dashboard smoke test: both pages render, targets are allow-listed only."""
from streamlit.testing.v1 import AppTest

from core.allowlist import is_target_allowed
from core.config import ROOT


def test_dashboard_pages_render(monkeypatch, tmp_path):
    monkeypatch.setattr("memory.db.ROOT", tmp_path)  # empty history DB
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "New scan"
    for name in at.selectbox[0].options:          # every selectable target maps to a local URL
        assert name.startswith(("college", "bank", "rag", "broken-chatbot", "ollama:"))
    at.sidebar.radio[0].set_value("History").run()
    assert not at.exception and at.title[0].value == "History"
    assert is_target_allowed("http://localhost:8001")
