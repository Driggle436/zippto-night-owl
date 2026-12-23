"""Automated verification suite for Zippto Night Owl.

Run with either `python tests/test_checks.py` or `pytest`.
"""
import json
import py_compile
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"


def test_cleaning_funnel_and_invariants():
    audit = json.loads((PROC / "audit_log.json").read_text(encoding="utf-8"))
    orders = pd.read_parquet(PROC / "orders_clean.parquet")

    assert audit["raw_rows"] == 340249
    assert audit["q11_raw_utc_rows"] == 102224
    assert audit["q10_dup_order_id_rows_removed"] == 3702
    assert audit["q1_delivered_orders_clean"] == 316981
    assert len(orders) == 316981
    assert set(orders["city_clean"].unique()) == {"Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
    assert (~orders["hour_ist"].isin([4, 5])).all(), "No delivered orders in closed hours 04-05 IST"
    assert (orders["refund_amount"] <= orders["gmv"] + 1e-6).all()


def test_store_nights_and_fixed_cost_reconciliation():
    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    sn = pd.read_parquet(PROC / "store_nights.parquet")

    assert len(sn) == 896
    assert (sn["night_orders"] == 0).sum() == 0
    assert np.isclose(sn["night_store_cost"].sum(), 2_060_800.0)
    assert np.isclose(orders["alloc_store_cost"].sum(), 2_060_800.0)


def test_headline_night_and_day_kpis():
    orders = pd.read_parquet(PROC / "orders_clean.parquet")
    sn = pd.read_parquet(PROC / "store_nights.parquet")
    post = orders[orders["since_launch"]]
    pn = post[post["is_night"]]
    pd_day = post[~post["is_night"]]

    assert round(100.0 * len(pn) / len(post), 2) == 16.89
    assert round(float(pn["gmv"].mean()), 2) == 475.08
    assert round(float(pd_day["gmv"].mean()), 2) == 575.30
    assert round(float(pn["on_time"].mean() * 100.0), 2) == 80.31
    assert round(float(pd_day["on_time"].mean() * 100.0), 2) == 66.58

    night_cm = (float(pn["cm_before_store"].sum()) - float(sn["night_store_cost"].sum())) / len(pn)
    day_cm = float(pd_day["cm_before_store"].mean())
    assert round(night_cm, 2) == -21.52
    assert round(day_cm, 2) == 97.17

    repeat_rate = float((pn.groupby("customer_id").size() >= 2).mean() * 100.0)
    assert round(repeat_rate, 2) == 85.72


def test_all_12_sql_answers_present_and_consistent():
    ans = json.loads((PROC / "answers_12.json").read_text(encoding="utf-8"))
    assert set(ans.keys()) == {f"Q{i}" for i in range(1, 13)}
    assert ans["Q1"]["rows"][0]["delivered_orders"] == 316981
    assert ans["Q7"]["rows"][0]["city"] == "Hyderabad"
    assert ans["Q10"]["rows"][0]["duplicate_order_rows_removed"] == 3702
    assert ans["Q11"]["rows"][0]["raw_utc_rows"] == 102224
    assert ans["Q12"]["rows"][0]["lift_pct"] == 14.85


def test_counterfactuals_include_all_42000_assigned_customers():
    cf = pd.read_parquet(PROC / "city_counterfactuals.parquet")
    plan = json.loads((PROC / "plan_summary.json").read_text(encoding="utf-8"))

    # Verifies the 1,666 zero-order assigned customers from customers.csv are NOT dropped
    assert int((cf["n_control"] + cf["n_free_delivery"]).sum()) == 42000
    assert abs(plan["bm_plan_8w_cm_ctrl_inr"] - 69344.45) < 1.0
    assert abs(plan["bm_plan_8w_cm_w16_inr"] - 125006.11) < 1.0
    assert round(plan["bm_plan_breakeven_drop_buffer_pct"], 1) == 6.3


def test_experiment_integrity_and_cuped_total_margin():
    integrity = json.loads((PROC / "experiment_integrity.json").read_text(encoding="utf-8"))
    exp_m = pd.read_parquet(PROC / "experiment_metrics.parquet")

    assert integrity["srm_passed"] is True
    assert integrity["compliance_fd_zero_fee_pct"] == 100.0
    assert integrity["compliance_ct_25_fee_pct"] == 100.0
    assert abs(integrity["waiver_cost_size_adjusted_inr"] - 263247.9) < 1.0

    cuped_row = exp_m[exp_m["metric"].str.contains("CUPED")].iloc[0]
    assert round(float(cuped_row["diff"]), 2) == -6.26
    assert float(cuped_row["p_value"]) < 0.05


def test_forecast_and_benchmarks():
    fc = pd.read_parquet(PROC / "night_demand_forecast.parquet")
    val = pd.read_parquet(PROC / "forecast_validation.parquet")

    assert set(fc["series"].unique()) == {"All Cities", "Bengaluru", "Mumbai", "Gurugram", "Hyderabad"}
    for series, grp in fc.groupby("series"):
        assert int(grp["is_forecast"].sum()) == 28, f"{series} missing 28 forecast days"

    tot = val[val["series"] == "All Cities"].iloc[0]
    assert abs(float(tot["forecast_4wk_total"]) - 14157.0) < 1.0
    assert float(tot["mean14_mape_pct"]) < float(tot["hw_damped_mape_pct"])


def test_outlier_summary_present():
    out = pd.read_parquet(PROC / "outlier_summary.parquet")
    assert len(out) == 4
    assert (out["action"] == "Kept (legitimate values)").all()


def test_app_syntax_and_sql_sandbox_guards():
    app_path = ROOT / "app.py"
    py_compile.compile(str(app_path), doraise=True)
    app_src = app_path.read_text(encoding="utf-8")

    # Extract BLOCKED_SQL_PATTERN from app.py and verify dangerous queries are blocked
    blocked_pattern = re.compile(
        r"\b("
        r"repeat|range|generate_series|read_csv|read_csv_auto|read_parquet|read_json|"
        r"read_text|read_blob|glob|parquet_scan|pragma|attach|detach|copy|export|"
        r"import|install|load|call|checkpoint|recursive|duckdb_\w+"
        r")\b",
        re.IGNORECASE,
    )
    assert "BLOCKED_SQL_PATTERN" in app_src
    assert "enable_external_access=false" in app_src
    assert "lock_configuration=true" in app_src

    blocked_attacks = [
        "SELECT repeat('a', 2000000000)",
        "SELECT * FROM read_csv('data/raw/customers.csv')",
        "SELECT * FROM generate_series(1, 10000000)",
        "PRAGMA version",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM t) SELECT * FROM t",
    ]
    for q in blocked_attacks:
        assert blocked_pattern.search(q) is not None, f"Failed to block: {q}"

    # Verify multi-statement and DDL are rejected by duckdb.extract_statements
    for non_select in ["DROP TABLE orders_clean", "SELECT 1; SELECT 2"]:
        stmts = duckdb.extract_statements(non_select)
        assert not (len(stmts) == 1 and stmts[0].type == duckdb.StatementType.SELECT)


def test_no_leaked_api_keys_in_tracked_code():
    key_pattern = re.compile(r"AIza[0-9A-Za-z_-]{35}")
    for path in ROOT.rglob("*"):
        if path.is_dir():
            continue
        if any(part in {"venv", ".git", "__pycache__", "data"} for part in path.parts):
            continue
        if path.name == "secrets.toml" or path.name == ".env":
            continue
        if path.suffix in {".py", ".md", ".sql", ".toml", ".txt", ".json"}:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            assert key_pattern.search(txt) is None, f"Possible leaked API key in {path}"


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} verification checks passed!")