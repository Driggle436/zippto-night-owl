import json
import re
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
SQL_PATH = Path("sql/answers_12.sql")
CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]


def parse_sql_blocks(sql_text: str) -> dict[str, str]:
    pattern = re.compile(r"(-- Q\d+:.*?)(?=(?:\n-- Q\d+:)|\Z)", re.DOTALL)
    blocks: dict[str, str] = {}
    for match in pattern.finditer(sql_text):
        block = match.group(1).strip()
        q_key = re.search(r"-- (Q\d+):", block).group(1)
        blocks[q_key] = block.rstrip(";").strip()
    return blocks


def main() -> None:
    con = duckdb.connect(database=":memory:")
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

    # 1. Execute all 12 SQL queries (M3)
    queries = parse_sql_blocks(SQL_PATH.read_text(encoding="utf-8"))
    assert len(queries) == 12
    answers_payload: dict = {}
    for q_key, q_sql in queries.items():
        df_res = con.execute(q_sql).df()
        answers_payload[q_key] = {"sql": q_sql, "rows": df_res.to_dict(orient="records")}

    assert answers_payload["Q1"]["rows"][0]["delivered_orders"] == 316981
    assert answers_payload["Q7"]["rows"][0]["city"] == "Hyderabad"
    assert answers_payload["Q10"]["rows"][0]["duplicate_order_rows_removed"] == 3702
    assert answers_payload["Q11"]["rows"][0]["raw_utc_rows"] == 102224

    with open(PROC_DIR / "answers_12.json", "w", encoding="utf-8") as f:
        json.dump(answers_payload, f, indent=2)

    # 2. M2 Unit Economics waterfalls
    with open(RAW_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    gm_rate = float(cost_sheet["gross_margin_on_goods"])

    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    store_nights = pd.read_parquet(PROC_DIR / "store_nights.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")
    customers = pd.read_csv(RAW_DIR / "customers.csv", usecols=["customer_id", "city"])

    post = orders[orders["since_launch"]]
    post_night = post[post["is_night"]]
    total_store_cost = float(store_nights["night_store_cost"].sum())
    assert np.isclose(post["alloc_store_cost"].sum(), total_store_cost)

    # 2A. By Hour Band
    hb_order = [
        "00-01 (Night)", "01-02 (Night)", "02-03 (Night)", "03-04 (Night)",
        "06-12 (Morning)", "12-17 (Afternoon)", "17-22 (Evening)", "22-24 (Late Eve)",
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
            store_cost_sn_alloc=("alloc_store_cost", "mean"),
        )
    )
    ue_hb["cm_per_order"] = ue_hb["cm_before_store"] - ue_hb["store_cost_sn_alloc"]
    ue_hb["store_cost_equal_hr"] = np.where(
        ue_hb["is_night"], (total_store_cost / 4.0) / ue_hb["orders"], 0.0
    )
    ue_hb["cm_per_order_equal_hr"] = ue_hb["cm_before_store"] - ue_hb["store_cost_equal_hr"]
    ue_hb["hour_band"] = pd.Categorical(ue_hb["hour_band"], categories=hb_order, ordered=True)
    ue_hb = ue_hb.sort_values("hour_band").reset_index(drop=True)

    # 2B. By City x Period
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
    ue_city["total_store_cost"] = np.where(ue_city["is_night"], ue_city["total_store_cost"], 0.0)
    ue_city["store_nights"] = np.where(ue_city["is_night"], ue_city["store_nights"], 0)
    ue_city["store_cost_per_order"] = ue_city["total_store_cost"] / ue_city["orders"]
    ue_city["cm_per_order"] = (ue_city["total_cm_before_store"] - ue_city["total_store_cost"]) / ue_city["orders"]
    ue_city["total_cm_inr"] = ue_city["total_cm_before_store"] - ue_city["total_store_cost"]
    ue_city["orders_per_store_night"] = np.where(
        ue_city["is_night"], ue_city["orders"] / ue_city["store_nights"], np.nan
    )
    ue_city["breakeven_orders_per_store_night"] = np.where(
        ue_city["is_night"], night_store_cost / ue_city["cm_before_store"], np.nan
    )

    # 2C. Night by Experiment Arm
    ue_group = (
        post_night.groupby("experiment_group", as_index=False)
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
    ue_group["breakeven_orders_per_store_night"] = night_store_cost / ue_group["cm_before_store"]

    # 3. Exact City Counterfactuals + 2,000-Resample Customer Bootstrap (uses ALL 42,000 customers.csv!)
    u_city = exp[["customer_id", "experiment_group"]].merge(customers, on="customer_id", how="left")
    assert u_city["city"].isna().sum() == 0
    pn_u_cm = post_night.groupby("customer_id")["cm_before_store"].sum()
    u_city["night_cm"] = u_city["customer_id"].map(pn_u_cm).fillna(0.0)

    rng = np.random.default_rng(42)
    B = 2000
    cf_rows = []
    boot_draws = {}

    for city in CITIES:
        sub = post_night[post_night["city_clean"] == city]
        ctrl = sub[sub["experiment_group"] == "control"]
        fd = sub[sub["experiment_group"] == "free_delivery"]

        c_users = u_city[u_city["city"] == city]
        n_ctrl = int((c_users["experiment_group"] == "control").sum())
        n_fd = int((c_users["experiment_group"] == "free_delivery").sum())
        n_tot = n_ctrl + n_fd

        sn_8w = 224.0  # 4 night stores x 56 days
        sn_w16 = 28.0  # 4 night stores x 7 days
        fixed_8w = sn_8w * night_store_cost

        ctrl_ord_8w = len(ctrl) * (n_tot / n_ctrl)
        fd_ord_8w = len(fd) * (n_tot / n_fd)
        w16_ord_8w = len(sub[sub["week_num"] == 16]) * 8.0

        ctrl_cm_ex = float(ctrl["cm_before_store"].mean())
        fd_cm_ex = float(fd["cm_before_store"].mean())

        net_cm_ctrl_8w = ctrl_ord_8w * ctrl_cm_ex - fixed_8w
        net_cm_w16_8w = w16_ord_8w * ctrl_cm_ex - fixed_8w

        # Vectorized customer-level bootstrap on control arm
        ctrl_u_vals = c_users.loc[c_users["experiment_group"] == "control", "night_cm"].to_numpy()
        idx = rng.integers(0, len(ctrl_u_vals), size=(B, len(ctrl_u_vals)))
        draws = ctrl_u_vals[idx].mean(axis=1) * n_tot - fixed_8w
        boot_draws[city] = draws

        be_ord_sn = night_store_cost / ctrl_cm_ex
        growth_needed_4st = max(0.0, (be_ord_sn / (ctrl_ord_8w / sn_8w) - 1.0) * 100.0)
        # 2 hub stores retaining 70% of control orders
        ord_sn_2hub = (ctrl_ord_8w * 0.70) / (sn_8w / 2.0)
        growth_needed_2hub = max(0.0, (be_ord_sn / ord_sn_2hub - 1.0) * 100.0)

        cf_rows.append(
            {
                "City": city,
                "n_control": n_ctrl,
                "n_free_delivery": n_fd,
                "actual_8w_ord_sn": round(len(sub) / sn_8w, 2),
                "ctrl_8w_ord_sn": round(ctrl_ord_8w / sn_8w, 2),
                "fd_8w_ord_sn": round(fd_ord_8w / sn_8w, 2),
                "w16_ord_sn": round(len(sub[sub["week_num"] == 16]) / sn_w16, 2),
                "ctrl_cm_ex_store": round(ctrl_cm_ex, 2),
                "fd_cm_ex_store": round(fd_cm_ex, 2),
                "cm_per_ord_ctrl_8w": round(net_cm_ctrl_8w / ctrl_ord_8w, 2),
                "cm_per_ord_w16": round(net_cm_w16_8w / w16_ord_8w, 2),
                "total_8w_cm_ctrl": round(net_cm_ctrl_8w, 2),
                "total_8w_cm_w16": round(net_cm_w16_8w, 2),
                "boot_ci95_low": round(float(np.percentile(draws, 2.5)), 2),
                "boot_ci95_high": round(float(np.percentile(draws, 97.5)), 2),
                "prob_profitable_pct": round(float((draws > 0).mean() * 100.0), 1),
                "growth_needed_4stores_pct": round(growth_needed_4st, 1),
                "growth_needed_2hubs_70ret_pct": round(growth_needed_2hub, 1),
            }
        )

    cf_df = pd.DataFrame(cf_rows)
    bm_df = cf_df[cf_df["City"].isin(["Bengaluru", "Mumbai"])]
    bm_total_ctrl = float(bm_df["total_8w_cm_ctrl"].sum())
    bm_total_w16 = float(bm_df["total_8w_cm_w16"].sum())
    bm_draws = boot_draws["Bengaluru"] + boot_draws["Mumbai"]
    bm_var_cm = bm_total_ctrl + (2 * 224.0 * night_store_cost)
    bm_breakeven_drop_pct = (bm_total_ctrl / bm_var_cm) * 100.0
    assert abs(bm_total_ctrl - 69344.46) < 2.0, f"Unexpected B+M total: {bm_total_ctrl}"

    # 4. Two-way sensitivity grid (Bengaluru + Mumbai: fee x demand kept %)
    sens_rows = []
    for fee in [0, 10, 15, 20, 25]:
        for kept_pct in [80, 90, 95, 100, 105, 110]:
            tot_cm = 0.0
            for _, r in bm_df.iterrows():
                var_cm = r["fd_cm_ex_store"] + (r["ctrl_cm_ex_store"] - r["fd_cm_ex_store"]) * (fee / 25.0)
                ord_sn = r["fd_8w_ord_sn"] + (r["ctrl_8w_ord_sn"] - r["fd_8w_ord_sn"]) * (fee / 25.0)
                ord_8w = ord_sn * 224.0 * (kept_pct / 100.0)
                tot_cm += ord_8w * var_cm - (224.0 * night_store_cost)
            sens_rows.append(
                {
                    "fee_inr": fee,
                    "demand_kept_pct": kept_pct,
                    "bm_8w_cm_inr": round(tot_cm, 2),
                    "bm_8w_cm_lakh": round(tot_cm / 1e5, 2),
                }
            )
    sens_df = pd.DataFrame(sens_rows)

    # 5. Quantified 2027 proposals math
    ctrl_night = post_night[post_night["experiment_group"] == "control"]
    pct_ge599 = float((ctrl_night["gmv"] >= 599).mean())
    small_mean = float(ctrl_night.loc[ctrl_night["gmv"] < 599, "gmv"].mean())
    giveaway_per_ord = pct_ge599 * 25.0
    gain_per_lifted = gm_rate * (599.0 - small_mean) - 25.0
    be_upsell_share = giveaway_per_ord / ((1.0 - pct_ge599) * gain_per_lifted)

    day_post = post[~post["is_night"]]
    day_ref_rate = float(day_post["refund_amount"].sum() / day_post["gmv"].sum())
    gmv_saved_refunds = float(post_night["refund_amount"].sum() - post_night["gmv"].sum() * day_ref_rate)

    summary_meta = {
        "bm_plan_8w_cm_ctrl_inr": round(bm_total_ctrl, 2),
        "bm_plan_8w_cm_w16_inr": round(bm_total_w16, 2),
        "bm_plan_boot_ci95_low_inr": round(float(np.percentile(bm_draws, 2.5)), 2),
        "bm_plan_boot_ci95_high_inr": round(float(np.percentile(bm_draws, 97.5)), 2),
        "bm_plan_prob_profitable_pct": round(float((bm_draws > 0).mean() * 100.0), 1),
        "bm_plan_breakeven_drop_buffer_pct": round(bm_breakeven_drop_pct, 2),
        "bm_plan_breakeven_demand_kept_pct": round(100.0 - bm_breakeven_drop_pct, 1),
        "proposal_599_already_qualifying_pct": round(pct_ge599 * 100.0, 1),
        "proposal_599_giveaway_per_ord_inr": round(giveaway_per_ord, 2),
        "proposal_599_small_basket_mean_inr": round(small_mean, 1),
        "proposal_599_gain_per_lifted_inr": round(gain_per_lifted, 2),
        "proposal_599_breakeven_upsell_pct": round(be_upsell_share * 100.0, 1),
        "proposal_refund_gmv_saved_8w_inr": round(gmv_saved_refunds, 0),
        "proposal_refund_margin_saved_8w_inr": round(gmv_saved_refunds * gm_rate, 0),
    }

    # Save all M2 artifacts
    ue_hb.to_parquet(PROC_DIR / "ue_by_hour_band.parquet", index=False)
    ue_city.to_parquet(PROC_DIR / "ue_by_city.parquet", index=False)
    ue_group.to_parquet(PROC_DIR / "ue_night_by_group.parquet", index=False)
    cf_df.to_parquet(PROC_DIR / "city_counterfactuals.parquet", index=False)
    sens_df.to_parquet(PROC_DIR / "sensitivity_grid.parquet", index=False)
    with open(PROC_DIR / "plan_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2)

    print("M2 + M3 complete! Exact City Counterfactuals (2,000-resample bootstrap):")
    print(
        cf_df[
            ["City", "actual_8w_ord_sn", "ctrl_8w_ord_sn", "cm_per_ord_ctrl_8w",
             "cm_per_ord_w16", "total_8w_cm_ctrl", "boot_ci95_low", "boot_ci95_high", "prob_profitable_pct"]
        ].to_string(index=False)
    )
    print("\nPlan Summary & 2027 Proposal Math:")
    print(json.dumps(summary_meta, indent=2))


if __name__ == "__main__":
    main()