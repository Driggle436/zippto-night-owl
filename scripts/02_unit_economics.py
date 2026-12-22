import json
import re
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
SQL_PATH = Path("sql/answers_12.sql")


def parse_sql_blocks(sql_text: str) -> dict[str, str]:
    """Split sql/answers_12.sql into a dict keyed by Q1..Q12."""
    pattern = re.compile(r"(-- Q\d+:.*?)(?=(?:\n-- Q\d+:)|\Z)", re.DOTALL)
    blocks: dict[str, str] = {}
    for match in pattern.finditer(sql_text):
        block = match.group(1).strip()
        q_key = re.search(r"-- (Q\d+):", block).group(1)
        # Strip trailing semicolon for clean execution
        blocks[q_key] = block.rstrip(";").strip()
    return blocks


def main() -> None:
    con = duckdb.connect(database=":memory:")

    # Register views (force created_at as VARCHAR on raw CSV so 'Z' suffix stays intact)
    con.execute(
        f"""
        CREATE VIEW orders_raw AS
        SELECT * FROM read_csv(
            '{(RAW_DIR / "orders.csv").as_posix()}',
            header = true,
            types = {{'created_at': 'VARCHAR'}}
        );
        CREATE VIEW orders_clean AS
        SELECT * FROM read_parquet('{(PROC_DIR / "orders_clean.parquet").as_posix()}');
        CREATE VIEW store_nights AS
        SELECT * FROM read_parquet('{(PROC_DIR / "store_nights.parquet").as_posix()}');
        CREATE VIEW experiment_assignment AS
        SELECT * FROM read_parquet('{(PROC_DIR / "experiment_assignment.parquet").as_posix()}');
        """
    )

    # ------------------------------------------------------------------
    # 1. Execute and verify all 12 SQL queries (M3)
    # ------------------------------------------------------------------
    queries = parse_sql_blocks(SQL_PATH.read_text(encoding="utf-8"))
    assert len(queries) == 12, f"Expected 12 queries, found {len(queries)}"

    answers_payload: dict = {}
    print("=" * 72)
    print("M3: THE 12 BUSINESS QUESTIONS (EXECUTED VIA DUCKDB)")
    print("=" * 72)
    for q_key, q_sql in queries.items():
        df_res = con.execute(q_sql).df()
        answers_payload[q_key] = {
            "sql": q_sql,
            "rows": df_res.to_dict(orient="records"),
        }
        print(f"\n--- {q_key} ---")
        print(df_res.to_string(index=False))

    # Hard sanity assertions on key answers
    assert answers_payload["Q1"]["rows"][0]["delivered_orders"] == 316981
    assert answers_payload["Q7"]["rows"][0]["city"] == "Hyderabad"
    assert answers_payload["Q10"]["rows"][0]["duplicate_order_rows_removed"] == 3702
    assert answers_payload["Q11"]["rows"][0]["raw_utc_rows"] == 102224

    with open(PROC_DIR / "answers_12.json", "w", encoding="utf-8") as f:
        json.dump(answers_payload, f, indent=2)

    # ------------------------------------------------------------------
    # 2. Build M2 Unit Economics waterfalls (since launch)
    # ------------------------------------------------------------------
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    store_nights = pd.read_parquet(PROC_DIR / "store_nights.parquet")
    post = orders[orders["since_launch"]].copy()

    # Exact store-night allocation per cost_sheet.json
    sn_counts = (
        post[post["is_night"]]
        .groupby(["store_id", "date_ist"])["order_id"]
        .transform("count")
    )
    post["allocated_store_cost"] = 0.0
    post.loc[post["is_night"], "allocated_store_cost"] = night_store_cost / sn_counts

    total_store_cost = float(store_nights["night_store_cost"].sum())
    assert np.isclose(post["allocated_store_cost"].sum(), total_store_cost)

    # 2A. By Hour Band
    hb_order = [
        "00-01 (Night)",
        "01-02 (Night)",
        "02-03 (Night)",
        "03-04 (Night)",
        "06-12 (Morning)",
        "12-17 (Afternoon)",
        "17-22 (Evening)",
        "22-24 (Late Eve)",
    ]
    ue_hb = (
        post.groupby("hour_band", as_index=False)
        .agg(
            is_night=("is_night", "first"),
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            avg_discount=("discount", "mean"),
            avg_gm_goods=("gross_margin_goods", "mean"),
            avg_delivery_fee=("delivery_fee", "mean"),
            avg_net_revenue=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost_per_order", "mean"),
            avg_packaging_cost=("packaging_cost", "mean"),
            cm_before_store=("cm_before_store", "mean"),
            store_cost_sn_alloc=("allocated_store_cost", "mean"),
        )
    )
    ue_hb["cm_per_order"] = ue_hb["cm_before_store"] - ue_hb["store_cost_sn_alloc"]
    # Sensitivity: equal-hour allocation (2300 / 4 = 575 INR per store-hour)
    ue_hb["store_cost_equal_hr"] = np.where(
        ue_hb["is_night"], (total_store_cost / 4.0) / ue_hb["orders"], 0.0
    )
    ue_hb["cm_per_order_equal_hr"] = (
        ue_hb["cm_before_store"] - ue_hb["store_cost_equal_hr"]
    )
    ue_hb["hour_band"] = pd.Categorical(
        ue_hb["hour_band"], categories=hb_order, ordered=True
    )
    ue_hb = ue_hb.sort_values("hour_band").reset_index(drop=True)

    # 2B. By City x Period (Night vs Day)
    city_sc = (
        store_nights.groupby("city", as_index=False)
        .agg(store_nights=("date_ist", "count"), total_store_cost=("night_store_cost", "sum"))
        .rename(columns={"city": "city_clean"})
    )
    ue_city = (
        post.groupby(["city_clean", "is_night"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            avg_discount=("discount", "mean"),
            avg_gm_goods=("gross_margin_goods", "mean"),
            avg_delivery_fee=("delivery_fee", "mean"),
            avg_net_revenue=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost_per_order", "mean"),
            avg_packaging_cost=("packaging_cost", "mean"),
            cm_before_store=("cm_before_store", "mean"),
            total_cm_before_store=("cm_before_store", "sum"),
        )
        .merge(city_sc, on="city_clean", how="left")
    )
    ue_city["period"] = np.where(ue_city["is_night"], "Night", "Day")
    ue_city["total_store_cost"] = np.where(
        ue_city["is_night"], ue_city["total_store_cost"], 0.0
    )
    ue_city["store_nights"] = np.where(ue_city["is_night"], ue_city["store_nights"], 0)
    ue_city["store_cost_per_order"] = ue_city["total_store_cost"] / ue_city["orders"]
    ue_city["cm_per_order"] = (
        ue_city["total_cm_before_store"] - ue_city["total_store_cost"]
    ) / ue_city["orders"]
    ue_city["total_cm_inr"] = (
        ue_city["total_cm_before_store"] - ue_city["total_store_cost"]
    )
    ue_city["orders_per_store_night"] = np.where(
        ue_city["is_night"], ue_city["orders"] / ue_city["store_nights"], np.nan
    )
    ue_city["breakeven_orders_per_store_night"] = np.where(
        ue_city["is_night"], night_store_cost / ue_city["cm_before_store"], np.nan
    )

    # 2C. Night Unit Economics by Experiment Group (Free Delivery vs Control)
    ue_group = (
        post[post["is_night"]]
        .groupby("experiment_group", as_index=False)
        .agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            avg_discount=("discount", "mean"),
            avg_delivery_fee=("delivery_fee", "mean"),
            avg_net_revenue=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost_per_order", "mean"),
            avg_packaging_cost=("packaging_cost", "mean"),
            cm_before_store=("cm_before_store", "mean"),
            total_cm_before_store=("cm_before_store", "sum"),
        )
    )
    ue_group["breakeven_orders_per_store_night"] = (
        night_store_cost / ue_group["cm_before_store"]
    )

    # Save M2 tables
    ue_hb.to_parquet(PROC_DIR / "ue_by_hour_band.parquet", index=False)
    ue_city.to_parquet(PROC_DIR / "ue_by_city.parquet", index=False)
    ue_group.to_parquet(PROC_DIR / "ue_night_by_group.parquet", index=False)

    print("\n" + "=" * 72)
    print("M2: UNIT ECONOMICS BY HOUR BAND (SINCE LAUNCH)")
    print("=" * 72)
    print(
        ue_hb[
            [
                "hour_band",
                "orders",
                "aov",
                "avg_net_revenue",
                "avg_rider_cost",
                "cm_before_store",
                "store_cost_sn_alloc",
                "cm_per_order",
                "cm_per_order_equal_hr",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("M2: NIGHT UNIT ECONOMICS BY CITY (SINCE LAUNCH)")
    print("=" * 72)
    print(
        ue_city[ue_city["is_night"]][
            [
                "city_clean",
                "orders",
                "orders_per_store_night",
                "cm_before_store",
                "store_cost_per_order",
                "cm_per_order",
                "breakeven_orders_per_store_night",
                "total_cm_inr",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("M2: NIGHT UNIT ECONOMICS BY EXPERIMENT GROUP (FREE DELIVERY VS CONTROL)")
    print("=" * 72)
    print(ue_group.round(2).to_string(index=False))


if __name__ == "__main__":
    main()