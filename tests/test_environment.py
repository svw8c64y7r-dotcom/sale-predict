"""Environment verification script and pytest checks for required libraries and dataset."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd


REQUIRED_MODULES: list[tuple[str, str]] = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("plotly", "plotly"),
    ("joblib", "joblib"),
    ("streamlit", "streamlit"),
    ("xgboost", "xgboost"),
    ("scipy", "scipy"),
    ("openpyxl", "openpyxl"),
    ("dateutil", "python-dateutil"),
    ("pytest", "pytest"),
    ("ruff", "ruff"),
    ("black", "black"),
]

REQUIRED_DIRECTORIES: list[str] = [
    "data",
    "models/saved_models",
    "src",
    "dashboard",
    "outputs/forecasts",
    "outputs/reports",
    "outputs/charts",
    "tests",
    ".venv",
]


def collect_installed_versions() -> dict[str, str]:
    """Import all required modules and return their installed versions."""
    versions: dict[str, str] = {}
    for import_name, dist_name in REQUIRED_MODULES:
        mod = importlib.import_module(import_name)
        versions[dist_name] = str(getattr(mod, "__version__", "installed"))
    return versions


def test_required_libraries_import_and_dataset_accessible() -> None:
    versions = collect_installed_versions()
    assert len(versions) == len(REQUIRED_MODULES)

    dataset_path = Path("data/daily_product_sales_2021-01-01_to_2026-11-30.csv")
    assert dataset_path.exists(), f"Missing dataset at {dataset_path}"
    df = pd.read_csv(dataset_path)
    assert len(df) == 10800
    assert {"Date", "Product", "Units_Sold"}.issubset(df.columns)

    for rel_dir in REQUIRED_DIRECTORIES:
        assert Path(rel_dir).is_dir(), f"Missing required directory: {rel_dir}"


if __name__ == "__main__":
    import sys

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    for pkg, ver in collect_installed_versions().items():
        print(f"  - {pkg}: {ver}")
    df = pd.read_csv("data/daily_product_sales_2021-01-01_to_2026-11-30.csv")
    print(f"Dataset verified: {len(df):,} rows, {df['Product'].nunique()} products")
