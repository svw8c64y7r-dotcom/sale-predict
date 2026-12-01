"""Tests for the FastAPI Vercel backend handlers and frontend HTML delivery."""

import json
from pathlib import Path

from api.index import (
    AskRequest,
    InventoryRequest,
    analyze_inventory,
    ask_sales_ai,
    download_forecast_csv,
    get_dataset_info,
    get_forecast,
    get_historical,
    get_models,
    get_overview,
    health_check,
    serve_home,
)


def test_fastapi_handlers_and_frontend_html():
    home_resp = serve_home()
    home_html = Path(home_resp.path).read_text(encoding="utf-8")
    assert "SalesForecast AI" in home_html

    health = health_check()
    assert health["status"] == "ok"
    assert health["total_records"] == 10800
    assert health["model_loaded"] is True
    json.dumps(health)

    ov = get_overview()
    assert ov["kpis"]["total_records"] == 10800
    json.dumps(ov)

    hist = get_historical(products="", start_date="", end_date="", granularity="Monthly")
    assert len(hist["all_products"]) == 5
    json.dumps(hist)

    models_payload = get_models(product="Bread")
    assert models_payload["loaded"] is True
    json.dumps(models_payload)

    fc = get_forecast(horizon=30, products="", algorithm="Best Model (Auto-Selected)")
    assert fc["start_date"] == "2026-12-01"
    assert len(fc["daily_wide"]) == 30
    json.dumps(fc)

    csv_resp = download_forecast_csv(horizon=7, products="", algorithm="Best Model (Auto-Selected)")
    assert "text/csv" in csv_resp.media_type
    assert "Bread" in csv_resp.body.decode("utf-8")

    inv = analyze_inventory(
        InventoryRequest(current_stock={"Bread": 500, "Milk": 1000}, safety_buffer_pct=10.0)
    )
    assert len(inv["stock_sufficiency"]) == 5
    json.dumps(inv)

    ds = get_dataset_info()
    assert ds["quality_report"]["is_valid"] is True
    json.dumps(ds)

    ask_res = ask_sales_ai(AskRequest(question="What will sales be for every product on 2026-12-25?"))
    assert ask_res["intent"] == "future_date"
    assert len(ask_res["table"]) == 5
    json.dumps(ask_res)
