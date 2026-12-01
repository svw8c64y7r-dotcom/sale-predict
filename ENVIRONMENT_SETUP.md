# Development Environment Setup

This guide documents the verified local Python environment for the **AI-Based Product Sales Prediction and Forecasting System**.

---

## 1. System & Python Overview

| Component | Verified Value |
| :--- | :--- |
| **Operating System** | Windows |
| **Python Version** | `Python 3.13.1` (CPython) |
| **Global Python Path** | `C:\Users\hngga\AppData\Local\Programs\Python\Python313\python.exe` |
| **Project Virtual Environment** | `.venv\` (`c:\Users\hngga\Downloads\sale prediction\.venv`) |
| **Virtual Env `pip` Version** | `pip 26.3` |
| **VS Code / Antigravity Config** | `.vscode/settings.json` configured to use `${workspaceFolder}\.venv\Scripts\python.exe` |

> **Python Version Note:** `Python 3.13.1` was already installed and active on `PATH` (while `py -0p` reports no launcher entries). All core data science, ML, and dashboard libraries—including `xgboost 3.4.1` and `streamlit 1.67.0`—run natively on `Python 3.13.1`, so downgrading to Python 3.11 or 3.12 is unnecessary.

---

## 2. Verified Packages Inside `.venv`

Verified by running `.\.venv\Scripts\python.exe tests\test_environment.py` and `.\.venv\Scripts\pip.exe check` (`No broken requirements found`):

| Category | Package | Installed Version | Purpose |
| :--- | :--- | :---: | :--- |
| **Data & Numerics** | `pandas` | `2.3.3` | CSV loading, cleaning, date & lag engineering |
| **Data & Numerics** | `numpy` | `2.3.4` | Numerical arrays and vector operations |
| **Machine Learning** | `scikit-learn` | `1.7.2` | Random Forest, Decision Tree, Gradient Boosting, `TimeSeriesSplit`, metrics |
| **Machine Learning** | `xgboost` | `3.4.1` | Gradient boosted decision trees (`XGBRegressor`) |
| **Machine Learning** | `scipy` | `1.18.1` | Scientific & statistical routines |
| **Serialization** | `joblib` | `1.5.2` | Saving and loading trained models & evaluation bundles |
| **Visualization** | `plotly` | `7.2.0` | Interactive charts in the Streamlit dashboard |
| **Visualization** | `matplotlib` | `3.11.2` | Statistical plots and static visualization support |
| **Visualization** | `seaborn` | `0.13.2` | Statistical data visualization |
| **Web Dashboard** | `streamlit` | `1.67.0` | Multi-page interactive analytics & AI assistant UI |
| **Files & Dates** | `openpyxl` | `3.1.5` | Excel/tabular spreadsheet export support |
| **Files & Dates** | `python-dateutil` | `4.0.0` | Date parsing utilities |
| **Testing & Quality** | `pytest` | `9.2.0` | Automated pipeline, API, and UI test runner |
| **Testing & Quality** | `ruff` | `0.17.6` | Fast Python linter |
| **Testing & Quality** | `black` | `26.10.1` | Deterministic Python code formatter |
| **API / Cloud (Optional)** | `fastapi` | `0.165.0` | Serverless API adapter (`api/index.py`) for Vercel |

*(Note: Optional `statsmodels` / `prophet` and heavy deep learning frameworks such as TensorFlow or PyTorch are intentionally not installed.)*

---

## 3. Virtual Environment Setup & Activation

If setting up on a fresh machine:

```powershell
# 1. Create the virtual environment inside the project root
python -m venv .venv

# 2. Activate in Windows PowerShell
.\.venv\Scripts\Activate.ps1

# 3. Install project dependencies inside .venv
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Vercel Serverless Note:** [requirements.txt](requirements.txt) includes the full local data science, dashboard, and code-quality stack. For size-constrained Vercel serverless builds (`500 MB` Python Lambda limit), use [requirements-vercel.txt](requirements-vercel.txt) (`xgboost-cpu` + FastAPI without Streamlit/Matplotlib/Pytest).

---

## 4. Verification & Execution Commands

### Verify Library Imports & Dataset Access
```powershell
.\.venv\Scripts\python.exe tests\test_environment.py
```

### Run Automated Tests (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Code Quality Tools (`ruff` & `black`)
```powershell
.\.venv\Scripts\ruff.exe check src dashboard tests app.py api
.\.venv\Scripts\black.exe --check src dashboard tests app.py api
```

### Launch the Streamlit Dashboard (`app.py`)
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
Then open `http://localhost:8501` in your browser.

---

## 5. Troubleshooting

- **PowerShell script execution policy blocks `Activate.ps1`:**  
  Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, or invoke `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\streamlit.exe` directly without activating.
- **`ModuleNotFoundError: No module named '_loss'` when loading `.joblib` models:**  
  Ensure `scikit-learn==1.7.2`, `pandas==2.3.3`, `numpy==2.3.4`, and `joblib==1.5.2` are active (matching the persisted bundle), or click **Train / Retrain All Models** on page **3. AI Model Training** to regenerate the bundle with your current environment.
- **Matplotlib font cache lock warning in restricted sandboxes:**  
  Set `MPLCONFIGDIR` to a writable directory before running scripts if `C:\Users\<user>\.matplotlib` is read-only.
- **IDE picks global Python instead of `.venv`:**  
  Confirm [.vscode/settings.json](.vscode/settings.json) points `"python.defaultInterpreterPath"` to `${workspaceFolder}\.venv\Scripts\python.exe` and reload the VS Code / Antigravity window.
