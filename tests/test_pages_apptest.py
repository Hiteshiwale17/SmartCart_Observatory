"""Streamlit AppTest smoke tests for app.py and every registered page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_ROOT / "app.py"
PAGES_DIR = PROJECT_ROOT / "pages"
ALL_PAGE_RELPATHS = [f"pages/{p.name}" for p in sorted(PAGES_DIR.glob("*.py"))]


def test_app_entrypoint_loads():
    """Main entrypoint with navigation shell must load cleanly."""
    at = AppTest.from_file(str(APP_FILE), default_timeout=25).run()
    assert not at.exception, f"app.py raised: {at.exception}"


@pytest.mark.parametrize("page_rel", ALL_PAGE_RELPATHS)
def test_page_renders_inside_navigation(page_rel: str):
    """Every page navigated through `app.py` must render without exception."""
    at = AppTest.from_file(str(APP_FILE), default_timeout=25).run()
    at.switch_page(page_rel).run()
    assert not at.exception, f"{page_rel} raised: {at.exception}"
