"""Tests for the natural-language AI Sales & Forecast Assistant."""

from src.ai_assistant import answer_sales_question
from src.data_preprocessing import load_sales_csv, preprocess_sales_data
from src.model_training import load_model_bundle


def test_ai_assistant_answers_arbitrary_future_date_all_products():
    clean_df, _ = preprocess_sales_data(load_sales_csv("data/daily_product_sales_2021-01-01_to_2026-11-30.csv"))
    bundle = load_model_bundle()
    assert bundle is not None

    res = answer_sales_question(
        "What will sales be for all products on 2027-01-15?",
        clean_df=clean_df,
        bundle=bundle,
    )
    assert res["intent"] == "future_date"
    assert res["target_date"] == "2027-01-15"
    assert len(res["table"]) == 5
    returned_products = {row["Product"] for row in res["table"]}
    assert returned_products == {"Bread", "Milk", "Banana", "Biscuit", "Sugar"}
    assert all(row["Predicted_Units"] >= 0 for row in res["table"])


def test_ai_assistant_answers_historical_range_and_inventory():
    clean_df, _ = preprocess_sales_data(load_sales_csv("data/daily_product_sales_2021-01-01_to_2026-11-30.csv"))
    bundle = load_model_bundle()

    hist_res = answer_sales_question(
        "Show sales for all products on 2026-11-15",
        clean_df=clean_df,
        bundle=bundle,
    )
    assert hist_res["intent"] == "historical_date"
    assert len(hist_res["table"]) == 5

    month_res = answer_sales_question(
        "Forecast December 2026 for Bread and Milk",
        clean_df=clean_df,
        bundle=bundle,
    )
    assert month_res["intent"] == "future_range"
    assert {r["Product"] for r in month_res["table"]} == {"Bread", "Milk"}

    inv_res = answer_sales_question(
        "If I have 1200 Milk and 600 Bread in stock, how long will inventory last?",
        clean_df=clean_df,
        bundle=bundle,
    )
    assert inv_res["intent"] == "inventory_insights"
    assert "Milk" in inv_res["answer"]
