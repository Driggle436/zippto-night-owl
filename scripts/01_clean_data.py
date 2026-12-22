import json
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def assign_hour_band(h: int) -> str:
    if h == 0:
        return "00-01 (Night)"
    if h == 1:
        return "01-02 (Night)"
    if h == 2:
        return "02-03 (Night)"
    if h == 3:
        return "03-04 (Night)"
    if h < 12:
        return "06-12 (Morning)"
    if h < 17:
        return "12-17 (Afternoon)"
    if h < 22:
        return "17-22 (Evening)"
    return "22-24 (Late Eve)"


def main() -> None:
    # ------------------------------------------------------------------
    # 0. Load raw tables
    # ------------------------------------------------------------------
    orders_raw = pd.read_csv(RAW_DIR / "orders.csv")
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    riders = pd.read_csv(RAW_DIR / "riders.csv")
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
    cost_rider = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    audit: dict = {
        "raw_rows": int(len(orders_raw)),
        "raw_status_counts": orders_raw["status"].value_counts().to_dict(),
    }

    # ------------------------------------------------------------------
    # 1. Flag raw UTC timestamps BEFORE any filtering (answers Q11)
    # ------------------------------------------------------------------
    is_utc_raw = orders_raw["created_at"].astype(str).str.endswith("Z")
    audit["q11_raw_utc_rows"] = int(is_utc_raw.sum())
    assert audit["q11_raw_utc_rows"] == 102224
    assert (orders_raw.loc[is_utc_raw, "source_system"] == "legacy_pos").all()
    assert (orders_raw.loc[~is_utc_raw, "source_system"] == "app").all()

    # ------------------------------------------------------------------
    # 2. Standardize city spellings (13 raw variants -> 4 canonical cities)
    # ------------------------------------------------------------------
    city_map = {
        "bengaluru": "Bengaluru",
        "bangalore": "Bengaluru",
        "blr": "Bengaluru",
        "mumbai": "Mumbai",
        "bombay": "Mumbai",
        "gurugram": "Gurugram",
        "gurgaon": "Gurugram",
        "hyderabad": "Hyderabad",
        "hyd": "Hyderabad",
    }
    audit["raw_city_variants"] = orders_raw["city"].value_counts().to_dict()

    orders = orders_raw.copy()
    orders["is_utc_raw"] = is_utc_raw
    orders["city_clean"] = (
        orders["city"].astype(str).str.strip().str.lower().map(city_map)
    )
    assert orders["city_clean"].isna().sum() == 0, "Unmapped city variant found!"
    audit["city_rows_fixed"] = int((orders["city"] != orders["city_clean"]).sum())

    # ------------------------------------------------------------------
    # 3. Convert mixed UTC/IST timestamps -> unified IST wall-clock
    # ------------------------------------------------------------------
    ts_ist = pd.Series(pd.NaT, index=orders.index, dtype="datetime64[ns, Asia/Kolkata]")
    ts_ist.loc[is_utc_raw] = pd.to_datetime(
        orders.loc[is_utc_raw, "created_at"], utc=True
    ).dt.tz_convert("Asia/Kolkata")
    ts_ist.loc[~is_utc_raw] = pd.to_datetime(
        orders.loc[~is_utc_raw, "created_at"]
    ).dt.tz_localize("Asia/Kolkata")
    assert ts_ist.isna().sum() == 0

    # Store timezone-naive IST wall-clock so DuckDB & cloud servers never re-shift
    orders["created_at_ist"] = ts_ist.dt.tz_localize(None)

    # Save before-vs-after hour distribution for the M1 dashboard chart
    raw_hour_naive = pd.to_datetime(
        orders_raw["created_at"]
        .str.replace("Z", "", regex=False)
        .str.replace("T", " ", regex=False)
    ).dt.hour
    ist_hour_all = orders["created_at_ist"].dt.hour
    hour_shift = (
        pd.DataFrame({"hour": range(24)})
        .merge(
            raw_hour_naive.value_counts().rename("raw_naive_rows"),
            left_on="hour",
            right_index=True,
            how="left",
        )
        .merge(
            ist_hour_all.value_counts().rename("ist_fixed_rows"),
            left_on="hour",
            right_index=True,
            how="left",
        )
        .fillna(0)
    )
    hour_shift["raw_naive_rows"] = hour_shift["raw_naive_rows"].astype(int)
    hour_shift["ist_fixed_rows"] = hour_shift["ist_fixed_rows"].astype(int)

    audit["raw_midnight_to_4am_naive_rows"] = int((raw_hour_naive < 4).sum())
    audit["ist_midnight_to_4am_rows_all_raw"] = int((ist_hour_all < 4).sum())

    # ------------------------------------------------------------------
    # 4. Deduplicate on order_id (answers Q10)
    # ------------------------------------------------------------------
    audit["exact_dups_raw"] = int(orders_raw.duplicated().sum())
    audit["q10_dup_order_id_rows_removed"] = int(
        orders.duplicated(subset=["order_id"]).sum()
    )
    audit["dup_order_id_if_test_removed_first"] = int(
        orders.loc[~orders["is_test"]].duplicated(subset=["order_id"]).sum()
    )
    assert audit["q10_dup_order_id_rows_removed"] == 3702

    df = orders.drop_duplicates(subset=["order_id"], keep="first").copy()
    audit["rows_after_dedup"] = int(len(df))

    # ------------------------------------------------------------------
    # 5. Remove test orders
    # ------------------------------------------------------------------
    audit["raw_test_rows"] = int(orders_raw["is_test"].sum())
    audit["test_rows_removed_after_dedup"] = int(df["is_test"].sum())
    df = df[~df["is_test"]].copy()
    audit["rows_after_test_removal"] = int(len(df))
    audit["status_counts_after_dedup_and_test"] = df["status"].value_counts().to_dict()

    # ------------------------------------------------------------------
    # 6. Separate REFUNDED (-R negative rows), CANCELLED, and DELIVERED
    # ------------------------------------------------------------------
    refunds = df[df["status"] == "REFUNDED"].copy()
    refunds["orig_order_id"] = refunds["order_id"].str.replace(r"-R$", "", regex=True)
    assert refunds["orig_order_id"].duplicated().sum() == 0

    refund_agg = (
        refunds.groupby("orig_order_id", as_index=False)["gmv"]
        .sum()
        .rename(columns={"orig_order_id": "order_id", "gmv": "refund_gmv_neg"})
    )

    cancelled = df[df["status"] == "CANCELLED"].copy()
    deliv = df[df["status"] == "DELIVERED"].copy()
    assert len(deliv) == 316981
    assert refunds["orig_order_id"].isin(set(deliv["order_id"])).all(), "Orphan refund!"

    audit["refund_rows_linked"] = int(len(refunds))
    audit["cancelled_rows_excluded"] = int(len(cancelled))
    audit["q1_delivered_orders_clean"] = int(len(deliv))

    deliv = deliv.merge(refund_agg, on="order_id", how="left")
    deliv["refund_gmv_neg"] = deliv["refund_gmv_neg"].fillna(0.0)
    deliv["refund_amount"] = -deliv["refund_gmv_neg"]
    deliv["is_refunded"] = deliv["refund_amount"] > 0
    deliv["net_gmv"] = deliv["gmv"] + deliv["refund_gmv_neg"]

    # ------------------------------------------------------------------
    # 7. Time flags, dimension joins & unit economics columns
    # ------------------------------------------------------------------
    deliv["hour_ist"] = deliv["created_at_ist"].dt.hour
    deliv["date_ist"] = deliv["created_at_ist"].dt.floor("D")
    deliv["day_of_week"] = deliv["created_at_ist"].dt.day_name()
    deliv["is_night"] = deliv["hour_ist"] < 4  # 00:00-03:59:59 IST

    start_ts = pd.Timestamp("2026-08-03 00:00:00")
    launch_ts = pd.Timestamp("2026-09-28 00:00:00")
    deliv["week_num"] = ((deliv["created_at_ist"] - start_ts).dt.days // 7) + 1
    deliv["since_launch"] = deliv["created_at_ist"] >= launch_ts
    deliv["hour_band"] = deliv["hour_ist"].map(assign_hour_band)
    deliv["on_time"] = deliv["delivered_minutes"] <= deliv["promised_minutes"]

    # Validate referential integrity against stores & riders
    deliv = deliv.merge(
        stores[["store_id", "city", "night_enabled"]],
        on="store_id",
        how="left",
        suffixes=("", "_store"),
    )
    assert (deliv["city_clean"] == deliv["city_store"]).all()
    deliv.drop(columns=["city_store"], inplace=True)

    deliv = deliv.merge(
        riders[["rider_id", "city"]],
        on="rider_id",
        how="left",
        suffixes=("", "_rider"),
    )
    assert (deliv["city_clean"] == deliv["city_rider"]).all()
    deliv.drop(columns=["city_rider"], inplace=True)

    deliv = deliv.merge(
        exp[["customer_id", "experiment_group"]], on="customer_id", how="left"
    )
    assert deliv["experiment_group"].isna().sum() == 0

    deliv = deliv.merge(cost_rider, left_on="hour_ist", right_on="hour", how="left")
    deliv.drop(columns=["hour"], inplace=True)
    assert deliv["rider_cost_per_order"].isna().sum() == 0

    # Unit economics per cost_sheet.json
    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    deliv["gross_margin_goods"] = gm_rate * (deliv["gmv"] - deliv["discount"])
    deliv["net_revenue"] = deliv["gross_margin_goods"] + deliv["delivery_fee"]
    deliv["packaging_cost"] = pkg_cost
    deliv["cm_before_store"] = (
        deliv["net_revenue"] - deliv["rider_cost_per_order"] - deliv["packaging_cost"]
    )

    # ------------------------------------------------------------------
    # 8. Build complete store-nights grid (includes zero-order nights!)
    # ------------------------------------------------------------------
    night_stores = stores[stores["night_enabled"]][["store_id", "city"]].copy()
    post_dates = pd.date_range("2026-09-28", "2026-11-22", freq="D")

    store_nights = (
        night_stores.assign(_k=1)
        .merge(pd.DataFrame({"date_ist": post_dates, "_k": 1}), on="_k")
        .drop(columns=["_k"])
    )
    store_nights["week_num"] = ((store_nights["date_ist"] - start_ts).dt.days // 7) + 1
    store_nights["night_store_cost"] = night_store_cost

    sn_agg = (
        deliv[deliv["since_launch"] & deliv["is_night"]]
        .groupby(["store_id", "date_ist"], as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            night_cm_before_store=("cm_before_store", "sum"),
        )
    )
    store_nights = store_nights.merge(sn_agg, on=["store_id", "date_ist"], how="left")
    store_nights["night_orders"] = store_nights["night_orders"].fillna(0).astype(int)
    store_nights["night_cm_before_store"] = store_nights[
        "night_cm_before_store"
    ].fillna(0.0)
    store_nights["night_cm_after_store"] = (
        store_nights["night_cm_before_store"] - store_nights["night_store_cost"]
    )

    audit["total_store_nights"] = int(len(store_nights))
    audit["zero_order_store_nights"] = int((store_nights["night_orders"] == 0).sum())
    audit["total_night_store_cost_inr"] = float(store_nights["night_store_cost"].sum())

    # ------------------------------------------------------------------
    # 9. Export cleaned Parquet tables + audit JSON
    # ------------------------------------------------------------------
    deliv.to_parquet(OUT_DIR / "orders_clean.parquet", index=False)
    store_nights.to_parquet(OUT_DIR / "store_nights.parquet", index=False)
    refunds.to_parquet(OUT_DIR / "refunds_clean.parquet", index=False)
    exp.to_parquet(OUT_DIR / "experiment_assignment.parquet", index=False)
    hour_shift.to_parquet(OUT_DIR / "utc_hour_shift.parquet", index=False)
    with open(OUT_DIR / "audit_log.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("M1 cleaning complete! Key checkpoints:")
    print(f"  Raw rows:                    {audit['raw_rows']:,}")
    print(f"  Q11 Raw UTC rows:            {audit['q11_raw_utc_rows']:,}")
    print(f"  City rows standardized:      {audit['city_rows_fixed']:,}")
    print(f"  Q10 Duplicate rows removed:  {audit['q10_dup_order_id_rows_removed']:,}")
    print(f"  Test rows removed:           {audit['test_rows_removed_after_dedup']:,}")
    print(f"  Refund rows linked (-R):     {audit['refund_rows_linked']:,}")
    print(f"  Cancelled rows excluded:     {audit['cancelled_rows_excluded']:,}")
    print(f"  Q1 Clean delivered orders:   {audit['q1_delivered_orders_clean']:,}")
    print(
        f"  Night store-nights grid:     {audit['total_store_nights']} "
        f"(zero-order: {audit['zero_order_store_nights']}, "
        f"cost: INR {audit['total_night_store_cost_inr']:,.0f})"
    )


if __name__ == "__main__":
    main()