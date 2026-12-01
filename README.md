# AI-Based Product Sales Prediction & Forecasting System

An end-to-end machine learning application for daily product demand forecasting and inventory planning, built with **Python**, **Pandas**, **Scikit-learn**, **XGBoost**, **Plotly**, **Joblib**, and an interactive **7-page Streamlit dashboard**.

> **Important Synthetic Data Notice**  
> The included dataset (`data/daily_product_sales_2021-01-01_to_2026-11-30.csv`) contains **synthetically generated historical sales figures** created for modeling, forecasting, and analytics demonstration. It does **not** represent real business transaction records.  
> Similarly, the Inventory Insights module does **not** assume or fabricate current stock on hand—stock sufficiency and shortage warnings are calculated solely from **predicted demand** combined with **user-entered current stock quantities**.

---

## 1. Problem Statement & Objectives

Retail and consumer-goods teams need accurate daily SKU-level demand estimates to prevent stockouts and overstocking while understanding calendar seasonality (weekday vs. weekend shifts, month-end cycles, and multi-week momentum).

**Project Objectives:**
- Validate, clean, and preprocess historical daily multi-product sales CSV files with reusable schema checks.
- Engineer strictly causal calendar and lag/rolling sales features without future data leakage.
- Train separate regression models per product (`Bread`, `Milk`, `Banana`, `Biscuit`, `Sugar`) across multiple algorithms and compare them chronologically against naive baselines.
- Evaluate models transparently on a 90-day chronological holdout window using **recursive multi-step prediction** (no actual test-period sales fed into features).
- Forecast future daily sales for **7, 30, 60, and 90 days** starting **December 1, 2026**, with downloadable CSV tables.
- Translate predicted demand into practical inventory planning insights (daily/weekly/monthly demand, trend direction, stock requirements, and user-entered stock sufficiency checks).
- Persist trained models, evaluation metrics, configuration, and tail history with **Joblib** so the dashboard loads immediately on restart and supports retraining on newly uploaded datasets.

---

## 2. Dataset Overview

- **File:** `data/daily_product_sales_2021-01-01_to_2026-11-30.csv`
- **Date Range:** `2021-01-01` to `2026-11-30` (2,160 consecutive days)
- **Frequency:** Daily
- **Products (5):** `Banana`, `Biscuit`, `Bread`, `Milk`, `Sugar`
- **Total Records:** `10,800` (2,160 days × 5 products)
- **Data Type:** Synthetically generated daily unit sales (`Units_Sold` ranges from `46` to `410`)
- **Columns:**
  - `Date`, `Product`, `Units_Sold`
  - `Day_Of_Week`, `Day_Of_Month`, `Month`, `Quarter`, `Year`
  - `Is_Weekend`, `Is_Month_Start`, `Is_Month_End`

### Preprocessing & Quality Checks (`src/data_preprocessing.py`)
Every loaded or uploaded CSV goes through `preprocess_sales_data`:
1. Schema validation requiring `Date`, `Product`, and `Units_Sold`.
2. Strict datetime parsing and removal of unparseable dates.
3. Detection and handling of missing values, duplicate `(Date, Product)` rows, and negative/invalid sales quantities.
4. Product completeness check and chronological sorting per product.
5. Missing-date gap detection and optional daily grid completion (`fill_missing_dates=True`).
6. Summary output via `DataQualityReport` displayed in the dashboard.

---

## 3. Feature Engineering & Data Leakage Prevention

Implemented in `src/feature_engineering.py`, all features for target date \(t\) use **only information available prior to \(t\)**:

- **Calendar Features:** `day`, `day_of_week`, `week`, `month`, `quarter`, `year`, `is_weekend`, `is_month_start`, `is_month_end`, `day_of_year`, and `trend_day` (elapsed days since series start).
- **Historical Lag & Rolling Features (strictly shifted by `shift(1)`):**
  - `lag_1`: previous day's sales
  - `lag_7`: sales 7 days ago
  - `lag_14`: sales 14 days ago
  - `lag_28`: sales 28 days ago
  - `rolling_mean_7`: 7-day rolling mean ending at \(t-1\)
  - `rolling_mean_14`: 14-day rolling mean ending at \(t-1\)
  - `rolling_mean_30`: 30-day rolling mean ending at \(t-1\)

During both **90-day test evaluation** and **future forecasting**, predictions are rolled forward day-by-day using `build_single_forecast_row`: each predicted day's non-negative rounded output is appended to the working history to compute features for subsequent days. No actual future sales are ever used.

---

## 4. Machine Learning Models & Validation Strategy

Each product is modeled independently in `src/model_training.py`:

- **Candidate ML Algorithms:**
  1. `Random Forest` (`RandomForestRegressor`)
  2. `Decision Tree` (`DecisionTreeRegressor`)
  3. `Gradient Boosting` (`GradientBoostingRegressor`)
  4. `XGBoost` (`XGBRegressor`)
- **Forecasting Baselines:**
  1. `Baseline: Previous Day`
  2. `Baseline: Previous Week Same Day`
- **Chronological Splitting (No Random Shuffling):**
  - Training history: records before the final 90 days
  - Holdout test window: final **90 days** (`2026-09-02` to `2026-11-30`), evaluated recursively
  - Cross-validation: 5-fold expanding `TimeSeriesSplit` on training history
- **Model Selection:** Best ML model per product is selected dynamically by lowest **90-day recursive holdout RMSE** rather than hardcoding a single algorithm. Final deployable models are then refit on the full historical dataset and persisted via Joblib (`models/saved_models/sales_forecasting_bundle.joblib`).

---

## 5. Observed Model Evaluation Results

Metrics computed on the **90-day chronological holdout window** (`2026-09-02` to `2026-11-30`, recursive multi-step prediction without future actuals) and saved to `outputs/reports/model_evaluation_metrics.csv`:

| Product | Selected Best Model | MAE | MSE | RMSE | R² Score |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Banana** | Random Forest | 12.476 | 213.391 | 14.608 | 0.1317 |
| **Biscuit** | XGBoost | 11.693 | 241.035 | 15.525 | 0.2982 |
| **Bread** | XGBoost | 11.518 | 252.626 | 15.894 | 0.4597 |
| **Milk** | Random Forest | 15.285 | 384.335 | 19.604 | 0.0540 |
| **Sugar** | XGBoost | 6.852 | 76.229 | 8.731 | 0.1436 |

### All Model Comparison Summary
- **XGBoost** achieved the lowest RMSE on **Bread** (`15.894`, `R² = 0.4597`), **Biscuit** (`15.525`, `R² = 0.2982`), and **Sugar** (`8.731`, `R² = 0.1436`).
- **Random Forest** achieved the lowest RMSE on **Banana** (`14.608`, `R² = 0.1317`) and **Milk** (`19.604`, `R² = 0.0540`).
- Every selected ML model outperformed both naive baselines (`Baseline: Previous Day` and `Baseline: Previous Week Same Day`, which produced negative `R²` on most products due to error accumulation and day-to-day noise).
- **Honest Accuracy Note:** Because multi-step recursive forecasting over 90 days cannot observe real future demand shocks, `R²` scores are moderate (`0.0540` to `0.4597`). Forecasts are best treated as data-driven planning estimates rather than exact daily guarantees.

### Beginner-Friendly Metric Guide
- **MAE (Mean Absolute Error):** Average absolute difference (in units) between predicted and actual daily sales. Lower is better.
- **MSE (Mean Squared Error):** Average of squared errors; penalizes large misses heavily. Lower is better.
- **RMSE (Root Mean Squared Error):** Square root of MSE, expressed back in original unit sales (`Units_Sold`). Used here to select the best model per product.
- **R² Score:** Proportion of sales variance explained compared to predicting a flat historical mean (`1.0` = perfect, `0.0` = equivalent to constant average, `< 0` = worse than constant average).

---

## 6. Future Sales Prediction & Inventory Intelligence

Recursive multi-step forecasts start on **December 1, 2026** and support **7, 30, 60, and 90 days**. Pre-generated CSV exports are saved in `outputs/forecasts/`:
- `forecast_next_7_days_table.csv` / `_long.csv`
- `forecast_next_30_days_table.csv` / `_long.csv`
- `forecast_next_60_days_table.csv` / `_long.csv`
- `forecast_next_90_days_table.csv` / `_long.csv`

Sample predicted daily demand for the first 3 forecast days (`30-day` horizon):

| Date | Bread | Milk | Banana | Biscuit | Sugar | Total Units |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2026-12-01` | 157 | 321 | 112 | 106 | 88 | 784 |
| `2026-12-02` | 158 | 319 | 114 | 115 | 77 | 783 |
| `2026-12-03` | 145 | 321 | 112 | 118 | 77 | 773 |

### 90-Day Inventory Demand Intelligence Summary (`src/inventory_analysis.py`)
Compared against the trailing 30-day historical daily average (`±2.0%` trend threshold):

| Product | Recent 30D Daily Avg | Predicted Daily Demand | Predicted 7D Demand | Predicted 30D Demand | Est. 90D Stock Need | Trend vs. Recent 30D |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Milk** | 327.2 | 323.9 | 2,262 | 9,716 | 29,084 | Stable (`-1.03%`) — **Highest** |
| **Bread** | 156.9 | 156.6 | 1,095 | 4,699 | 13,080 | Stable (`-0.15%`) |
| **Biscuit** | 122.1 | 125.9 | 855 | 3,778 | 10,027 | Increasing (`+3.14%`) |
| **Banana** | 122.7 | 118.5 | 845 | 3,555 | 10,684 | Decreasing (`-3.45%`) |
| **Sugar** | 86.2 | 82.1 | 565 | 2,463 | 6,939 | Decreasing (`-4.72%`) — **Lowest** |

---

## 7. Streamlit Web Dashboard (7 Pages)

Run `streamlit run app.py` to explore the interactive analytics platform:

1. **Overview Dashboard (`dashboard/overview.py`):** KPI summary cards (total historical units, product count, records, daily average, top/bottom products), overall daily sales trend, and product-wise comparison bar chart.
2. **Historical Sales Analysis (`dashboard/historical_analysis.py`):** Interactive product selector, date range filter, daily/weekly/monthly aggregation views, and multi-product comparison charts.
3. **AI Model Training (`dashboard/model_training.py`):** One-click retraining button with live progress bar, CV/test status, evaluation metric tables, and Joblib bundle persistence.
4. **Future Sales Prediction (`dashboard/forecasting.py`):** Horizon selector (7 / 30 / 60 / 90 days), product & algorithm filters, daily/weekly/monthly demand tables, historical-vs-predicted + forecast timeline charts, and CSV download.
5. **Inventory Insights (`dashboard/inventory.py`):** Demand rankings, increasing/decreasing alerts, 7/30/90-day stock requirements, interactive current stock quantity inputs, safety buffer percentage, days-of-cover estimation, and shortage warnings.
6. **Dataset Management (`dashboard/dataset_management.py`):** Upload custom CSV datasets, inspect schema validation, missing values, duplicates, and summary statistics, and trigger dataset updates for retraining.
7. **Model Performance (`dashboard/model_performance.py`):** Side-by-side MAE/MSE/RMSE/R² bar charts, per-product winning model highlights, beginner-friendly metric guide, and 90-day holdout actual-vs-predicted curves.

---

## 8. Project Structure

```text
sale prediction/
├── app.py                              # Main Streamlit entry point & sidebar navigation
├── api/
│   └── index.py                        # FastAPI serverless backend for Vercel deployment
├── public/
│   └── index.html                      # Interactive 7-page Plotly.js web frontend for Vercel
├── vercel.json                         # Vercel routing & Python serverless config
├── requirements.txt                    # Core ML & Vercel API dependencies
├── requirements-streamlit.txt          # Full local Streamlit, Plotly & Pytest dependencies
├── README.md                           # Project documentation
├── data/
│   └── daily_product_sales_2021-01-01_to_2026-11-30.csv
├── models/
│   └── saved_models/
│       └── sales_forecasting_bundle.joblib
├── outputs/
│   ├── forecasts/
│   │   ├── forecast_next_7_days_table.csv / _long.csv
│   │   ├── forecast_next_30_days_table.csv / _long.csv
│   │   ├── forecast_next_60_days_table.csv / _long.csv
│   │   └── forecast_next_90_days_table.csv / _long.csv
│   └── reports/
│       └── model_evaluation_metrics.csv
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py           # CSV loading, schema validation, quality report
│   ├── feature_engineering.py          # Leak-free calendar, lag, and rolling features
│   ├── model_training.py               # Chronological CV/test split, training, Joblib bundle
│   ├── model_evaluation.py             # MAE/MSE/RMSE/R² metrics & best-model selection
│   ├── forecasting.py                  # Recursive multi-step 7/30/60/90-day forecasting
│   └── inventory_analysis.py           # Demand intelligence & stock sufficiency checks
├── dashboard/
│   ├── __init__.py
│   ├── ui_helpers.py                   # Theme styling, Plotly defaults, color palettes
│   ├── overview.py                     # Page 1: Overview Dashboard
│   ├── historical_analysis.py          # Page 2: Historical Sales Analysis
│   ├── model_training.py               # Page 3: AI Model Training
│   ├── forecasting.py                  # Page 4: Future Sales Prediction
│   ├── inventory.py                    # Page 5: Inventory Insights
│   ├── dataset_management.py           # Page 6: Dataset Management
│   └── model_performance.py            # Page 7: Model Performance
└── tests/
    ├── test_api.py                     # FastAPI endpoint & HTML delivery tests
    ├── test_pipeline.py                # Preprocessing, leakage, training, forecast tests
    └── test_dashboard.py               # Streamlit AppTest coverage across all 7 pages
```

---

## 9. Installation & Usage

### Prerequisites
- Python `3.10+` (developed and verified on Python `3.13.1`)

### Install Dependencies (Local Streamlit + Full Suite)
```powershell
pip install -r requirements-streamlit.txt
```

### Launch the Streamlit Web Dashboard
```powershell
streamlit run app.py
```
Then open `http://localhost:8501` in your browser. The pre-trained Joblib bundle loads automatically on startup; you can retrain anytime from **3. AI Model Training** or upload a new CSV in **6. Dataset Management**.

### Deploy on Vercel
The repository includes a serverless FastAPI backend (`api/index.py`), static Plotly.js 7-page frontend (`public/index.html`), and `vercel.json`:
```powershell
vercel --prod
```

### Run the Automated Test Suite
```powershell
python -m pytest -v
```

---

## 10. Limitations & Future Enhancements

**Current Limitations:**
- Recursive multi-step forecasting feeds predicted values into lag/rolling features over long horizons (`60–90` days), causing uncertainty to compound and smoothing out unexpected spikes.
- The synthetic dataset includes only date and historical volume columns—no price changes, promotions, holidays, or weather covariates.
- Inventory calculations rely strictly on predicted demand and user-entered stock counts without automated supplier lead-time integration.

**Potential Future Enhancements:**
- Add prediction intervals (quantile regression or conformal bounds) around point forecasts.
- Support exogenous regressors such as holidays, pricing tiers, and promotional flags when present in uploaded CSVs.
- Integrate lead-time-aware reorder points (ROP) and economic order quantity (EOQ) recommendations.
