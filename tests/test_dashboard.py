"""Streamlit AppTest verification across all 7 dashboard pages."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


PAGES = [
    "1. Overview Dashboard",
    "2. Historical Sales Analysis",
    "3. AI Model Training",
    "4. Future Sales Prediction",
    "5. Inventory Insights",
    "6. Dataset Management",
    "7. Model Performance",
    "8. AI Sales Assistant",
]


def test_all_seven_dashboard_pages_render_without_exceptions() -> None:
    """Every page in app.py must load, render widgets/charts, and raise no exceptions."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial page exception: {at.exception}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page '{page_name}': {at.exception}"
        assert len(at.markdown) > 0
