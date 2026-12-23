import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")


def welch_metric(
    a: pd.Series,
    b: pd.Series,
    metric: str,
    category: str,
    note: str = "",
    is_primary: bool = False,
) -> dict:
    m1, m0 = float(a.mean()), float(b.mean())
    diff = m1 - m0
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se

    if abs(m0) > 1e-9:
        lift_pct = (diff / m0) * 100.0
        lift_lo = (ci_lo / m0) * 100.0
        lift_hi = (ci_hi / m0) * 100.0
    else:
        lift_pct = lift_lo = lift_hi = np.nan

    return {
        "category": category,
        "metric": metric,
        "is_primary": is_primary,
        "free_delivery_mean": round(m1, 4),
        "control_mean": round(m0, 4),
        "diff": round(diff, 4),
        "ci_95_low": round(ci_lo, 4),
        "ci_95_high": round(ci_hi, 4),
        "lift_pct": round(float(lift_pct), 2) if not np.isnan(lift_pct) else None,
        "lift_ci_low_pct": round(float(lift_lo), 2) if not np.isnan(lift_lo) else None,
        "lift_ci_high_pct": round(float(lift_hi), 2) if not np.isnan(lift_hi) else None,
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
        "significant_5pct": bool(p_val < 0.05),
        "note": note,
    }


def compute_mde_row(a: pd.Series, b: pd.Series, metric: str) -> dict:
    m0 = float(b.mean())
    se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    # Two-sided alpha=0.05: z_alpha=1.96, z_80=0.8416, z_90=1.2816
    mde80 = (1.96 + 0.8416) * se
    mde90 = (1.96 + 1.2816) * se
    obs_lift = ((float(a.mean()) - m0) / m0) * 100.0
    return {
        "metric": metric,
        "control_mean": round(m0, 4),
        "mde_80_pct": round(100.0 * mde80 / m0, 1),
        "mde_90_pct": round(100.0 * mde90 / m0, 1),
        "observed_lift_pct": round(obs_lift, 1),
    }


def fit_city_or_total_forecast(daily_series: pd.Series, label: str) -> tuple[pd.DataFrame, dict]:
    s = daily_series.asfreq("D").fillna(0.0)
    train, test = s.iloc[:42], s.iloc[42:]

    # Baseline 1: Seasonal Naive
    sn_pred = np.tile(train.iloc[-7:].values, 2)
    sn_mae = float(np.mean(np.abs(test.values - sn_pred)))
    sn_mape = float(np.mean(np.abs((test.values - sn_pred) / np.maximum(test.values, 1.0))) * 100.0)

    # Baseline 2: Plain 14-day rolling mean
    m14_pred = np.full(14, float(train.iloc[-14:].mean()))
    m14_mae = float(np.mean(np.abs(test.values - m14_pred)))
    m14_mape = float(np.mean(np.abs((test.values - m14_pred) / np.maximum(test.values, 1.0))) * 100.0)

    # Candidate: Holt-Winters additive with damped trend & weekly seasonality
    hw_val = ExponentialSmoothing(
        train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    hw_pred = hw_val.forecast(14).values
    hw_mae = float(np.mean(np.abs(test.values - hw_pred)))
    hw_mape = float(np.mean(np.abs((test.values - hw_pred) / np.maximum(test.values, 1.0))) * 100.0)

    # Full 56-day fit -> 28-day forecast (Weeks 17-20)
    hw_full = ExponentialSmoothing(
        s, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    fc_vals = hw_full.forecast(28)
    resid_std = float(np.std(hw_full.resid, ddof=1))

    horizons = np.arange(1, 29)
    half_80 = 1.2816 * resid_std * np.sqrt(1.0 + 0.05 * (horizons - 1))
    half_95 = 1.9600 * resid_std * np.sqrt(1.0 + 0.05 * (horizons - 1))

    hist_df = pd.DataFrame(
        {
            "series": label,
            "date_ist": s.index,
            "is_forecast": False,
            "actual_orders": s.values,
            "forecast_orders": hw_full.fittedvalues.values,
            "ci80_low": np.nan,
            "ci80_high": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
        }
    )
    fut_df = pd.DataFrame(
        {
            "series": label,
            "date_ist": fc_vals.index,
            "is_forecast": True,
            "actual_orders": np.nan,
            "forecast_orders": np.maximum(fc_vals.values, 0.0),
            "ci80_low": np.maximum(fc_vals.values - half_80, 0.0),
            "ci80_high": fc_vals.values + half_80,
            "ci95_low": np.maximum(fc_vals.values - half_95, 0.0),
            "ci95_high": fc_vals.values + half_95,
        }
    )
    out_df = pd.concat([hist_df, fut_df], ignore_index=True)
    start_ts = pd.Timestamp("2026-08-03")
    out_df["week_num"] = ((out_df["date_ist"] - start_ts).dt.days // 7) + 1

    metrics = {
        "series": label,
        "holdout_days": 14,
        "mean14_mae": round(m14_mae, 2),
        "mean14_mape_pct": round(m14_mape, 2),
        "seasonal_naive_mae": round(sn_mae, 2),
        "seasonal_naive_mape_pct": round(sn_mape, 2),
        "hw_damped_mae": round(hw_mae, 2),
        "hw_damped_mape_pct": round(hw_mape, 2),
        "forecast_4wk_total": round(float(fut_df["forecast_orders"].sum()), 1),
        "forecast_4wk_ci95_low": round(float(fut_df["ci95_low"].sum()), 1),
        "forecast_4wk_ci95_high": round(float(fut_df["ci95_high"].sum()), 1),
        "mean14_4wk_proj": round(float(s.iloc[-14:].mean() * 28.0), 1),
    }
    return out_df, metrics


def main() -> None:
    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")
    customers = pd.read_csv(RAW_DIR / "customers.csv")

    pre = orders[~orders["since_launch"]]
    post_all = orders[orders["since_launch"]]
    post_night = post_all[post_all["is_night"]]
    post_day = post_all[~post_all["is_night"]]

    # 1. User-level ITT table (ALL 42,000 assigned users)
    u = exp[["customer_id", "experiment_group"]].merge(
        customers[["customer_id", "city", "signup_date"]], on="customer_id", how="left"
    )
    pre_agg = pre.groupby("customer_id").agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
        pre_cm=("cm_before_store", "sum"),
    )
    pn_agg = post_night.groupby("customer_id").agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_cm_ex_store=("cm_before_store", "sum"),
    )
    pd_agg = post_day.groupby("customer_id").agg(
        post_day_orders=("order_id", "count"),
        post_day_gmv=("gmv", "sum"),
        post_day_cm=("cm_before_store", "sum"),
    )

    u = (
        u.merge(pre_agg, on="customer_id", how="left")
        .merge(pn_agg, on="customer_id", how="left")
        .merge(pd_agg, on="customer_id", how="left")
    )
    num_cols = [
        "pre_orders", "pre_gmv", "pre_cm",
        "night_orders", "night_gmv", "night_cm_ex_store",
        "post_day_orders", "post_day_gmv", "post_day_cm",
    ]
    u[num_cols] = u[num_cols].fillna(0.0)
    u["converted_night"] = (u["night_orders"] >= 1).astype(float)
    u["repeat_night_itt"] = (u["night_orders"] >= 2).astype(float)
    u["day_orders_diff"] = u["post_day_orders"] - u["pre_orders"]
    u["day_gmv_diff"] = u["post_day_gmv"] - u["pre_gmv"]
    u["total_post_cm"] = u["post_day_cm"] + u["night_cm_ex_store"]

    # CUPED adjustment on Day + Night Total Variable Margin using pre_cm
    theta = float(np.cov(u["total_post_cm"], u["pre_cm"])[0, 1] / np.var(u["pre_cm"], ddof=1))
    u["cuped_total_cm"] = u["total_post_cm"] - theta * (u["pre_cm"] - u["pre_cm"].mean())

    fd = u[u["experiment_group"] == "free_delivery"]
    ct = u[u["experiment_group"] == "control"]

    # 2. SRM, Covariate Balance, Compliance & SUTVA Interference Check
    chi2_srm, p_srm = stats.chisquare([len(fd), len(ct)])
    ct_city = pd.crosstab(u["experiment_group"], u["city"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(ct_city)
    _, p_pre_ord = stats.ttest_ind(fd["pre_orders"], ct["pre_orders"], equal_var=False)
    _, p_pre_gmv = stats.ttest_ind(fd["pre_gmv"], ct["pre_gmv"], equal_var=False)

    pn_fd = post_night[post_night["experiment_group"] == "free_delivery"]
    pn_ct = post_night[post_night["experiment_group"] == "control"]
    assert float((pn_fd["delivery_fee"] == 0.0).mean()) == 1.0
    assert float((pn_ct["delivery_fee"] == 25.0).mean()) == 1.0

    # Empirical SUTVA check: did busy store-nights slow down control deliveries?
    ctrl_w9_del = float(pn_ct.loc[pn_ct["week_num"] == 9, "delivered_minutes"].mean())
    ctrl_w16_del = float(pn_ct.loc[pn_ct["week_num"] == 16, "delivered_minutes"].mean())
    sn_perf = post_night.groupby(["store_id", "date_ist"]).agg(
        n_orders=("order_id", "count"), avg_del=("delivered_minutes", "mean")
    )
    r_sutva, p_sutva = stats.pearsonr(sn_perf["n_orders"], sn_perf["avg_del"])

    waiver_raw = float(pn_ct["cm_before_store"].sum() - pn_fd["cm_before_store"].sum())
    waiver_size_adj = float((ct["night_cm_ex_store"].mean() - fd["night_cm_ex_store"].mean()) * len(fd))

    integrity = {
        "n_free_delivery": int(len(fd)),
        "n_control": int(len(ct)),
        "srm_chi2": round(float(chi2_srm), 4),
        "srm_p_value": round(float(p_srm), 4),
        "srm_passed": bool(p_srm > 0.05),
        "city_balance_chi2": round(float(chi2_city), 4),
        "city_balance_p_value": round(float(p_city), 4),
        "pre_orders_fd_mean": round(float(fd["pre_orders"].mean()), 4),
        "pre_orders_ct_mean": round(float(ct["pre_orders"].mean()), 4),
        "pre_orders_p_value": round(float(p_pre_ord), 4),
        "pre_gmv_fd_mean": round(float(fd["pre_gmv"].mean()), 2),
        "pre_gmv_ct_mean": round(float(ct["pre_gmv"].mean()), 2),
        "pre_gmv_p_value": round(float(p_pre_gmv), 4),
        "compliance_fd_zero_fee_pct": 100.0,
        "compliance_ct_25_fee_pct": 100.0,
        "waiver_cost_raw_inr": round(waiver_raw, 2),
        "waiver_cost_size_adjusted_inr": round(waiver_size_adj, 2),
        "sutva_ctrl_w9_deliv_min": round(ctrl_w9_del, 2),
        "sutva_ctrl_w16_deliv_min": round(ctrl_w16_del, 2),
        "sutva_sn_volume_deliv_r": round(float(r_sutva), 4),
        "sutva_sn_volume_deliv_p": round(float(p_sutva), 4),
    }

    # 3. Primary ITT, Conditional & Bonus #1 Halo Metrics
    results = [
        welch_metric(fd["converted_night"], ct["converted_night"], "Night Conversion Rate", "Primary ITT", "All 42,000 assigned users"),
        welch_metric(fd["night_orders"], ct["night_orders"], "Night Orders / Assigned User", "Primary ITT", "Primary metric; matches Q12 (+14.85%)", is_primary=True),
        welch_metric(fd["repeat_night_itt"], ct["repeat_night_itt"], "Night Repeat (2+) / Assigned User", "Primary ITT", "Unconditional ITT repeat rate"),
        welch_metric(fd["night_gmv"], ct["night_gmv"], "Night GMV / Assigned User (INR)", "Primary ITT", "Gross GMV across all assigned users"),
        welch_metric(fd["night_cm_ex_store"], ct["night_cm_ex_store"], "Night CM ex-Store / User (INR)", "Primary ITT", "Variable CM before fixed store cost"),
        welch_metric(
            fd.loc[fd["night_orders"] >= 1, "night_orders"],
            ct.loc[ct["night_orders"] >= 1, "night_orders"],
            "Night Orders / Night Buyer", "Conditional", "Conditional on >=1 night order (selection bias caveat)",
        ),
        welch_metric(
            fd.loc[fd["night_orders"] >= 1, "repeat_night_itt"],
            ct.loc[ct["night_orders"] >= 1, "repeat_night_itt"],
            "Night Repeat Rate | Night Buyer", "Conditional", "Conditional on >=1 night order",
        ),
        welch_metric(pn_fd["gmv"], pn_ct["gmv"], "Night AOV (INR / Order)", "Conditional", "Order-level AOV (conditional on ordering)"),
        welch_metric(pn_fd["cm_before_store"], pn_ct["cm_before_store"], "Night CM ex-Store / Order (INR)", "Conditional", "Order-level variable CM (-INR 24.73/order)"),
        welch_metric(fd["post_day_orders"], ct["post_day_orders"], "Causal ITT: Post-Launch Day Orders / User", "Bonus #1 Halo", "Randomized comparison (no detectable halo)"),
        welch_metric(fd["day_orders_diff"], ct["day_orders_diff"], "Causal DiD: Day Orders Change (Post - Pre)", "Bonus #1 Halo", "Difference-in-Differences on randomized arms"),
        welch_metric(fd["day_gmv_diff"], ct["day_gmv_diff"], "Causal DiD: Day GMV Change (Post - Pre, INR)", "Bonus #1 Halo", "Unresolved: passes BH (p=0.034), fails Bonferroni"),
        welch_metric(
            u.loc[u["converted_night"] == 1, "post_day_orders"],
            u.loc[u["converted_night"] == 0, "post_day_orders"],
            "Correlational: Night Buyers vs Day-Only Post Day Orders", "Bonus #1 Halo", "Observational comparison (not causal)",
        ),
        welch_metric(
            u.loc[u["converted_night"] == 1, "day_orders_diff"],
            u.loc[u["converted_night"] == 0, "day_orders_diff"],
            "Correlational DiD: Night Buyers vs Day-Only (Post - Pre)", "Bonus #1 Halo", "Observational DiD (mild substitution)",
        ),
        welch_metric(
            fd["cuped_total_cm"], ct["cuped_total_cm"],
            "Causal CUPED: Day + Night Total Var CM / User (INR)", "Bonus #1 Halo",
            "Pre-launch adjusted total margin: free delivery loses INR 6.26/user",
            is_primary=True,  # Reported alongside primary decision; unadjusted
        ),
    ]
    exp_metrics_df = pd.DataFrame(results)

    # Apply Bonferroni & Benjamini-Hochberg across the 13 secondary metrics
    sec_mask = ~exp_metrics_df["is_primary"]
    sec_p = exp_metrics_df.loc[sec_mask, "p_value"].to_numpy()
    exp_metrics_df["p_bonferroni"] = np.nan
    exp_metrics_df["p_bh"] = np.nan
    exp_metrics_df.loc[sec_mask, "p_bonferroni"] = np.minimum(sec_p * len(sec_p), 1.0)
    exp_metrics_df.loc[sec_mask, "p_bh"] = stats.false_discovery_control(sec_p, method="bh")

    # 4. Weekly Novelty Decay (Weeks 9-16)
    weekly_rows = []
    w16_fd = w16_ct = None
    for w in range(9, 17):
        w_ord = post_night[post_night["week_num"] == w].groupby("customer_id").size()
        w_fd = fd["customer_id"].map(w_ord).fillna(0.0)
        w_ct = ct["customer_id"].map(w_ord).fillna(0.0)
        if w == 16:
            w16_fd, w16_ct = w_fd, w_ct
        row = welch_metric(w_fd, w_ct, f"Week {w}", "Weekly Novelty")
        row["week_num"] = w
        row["fd_orders"] = int(w_fd.sum())
        row["ct_orders"] = int(w_ct.sum())
        weekly_rows.append(row)

    weekly_df = pd.DataFrame(weekly_rows)
    weekly_df["p_bonferroni"] = np.minimum(weekly_df["p_value"] * len(weekly_df), 1.0)

    slope, _, r_val, p_trend, _ = stats.linregress(weekly_df["week_num"], weekly_df["lift_pct"])
    integrity["novelty_lift_slope_pct_per_week"] = round(float(slope), 2)
    integrity["novelty_lift_trend_p_value"] = round(float(p_trend), 4)
    integrity["novelty_lift_r2"] = round(float(r_val**2), 4)

    # 5. MDE Power Table (80% & 90% power)
    mde_df = pd.DataFrame(
        [
            compute_mde_row(fd["converted_night"], ct["converted_night"], "Night Conversion Rate"),
            compute_mde_row(fd["night_orders"], ct["night_orders"], "Night Orders / User (Primary)"),
            compute_mde_row(fd["repeat_night_itt"], ct["repeat_night_itt"], "Night Repeat (2+) / User"),
            compute_mde_row(fd["night_gmv"], ct["night_gmv"], "Night GMV / User"),
            compute_mde_row(fd["night_cm_ex_store"], ct["night_cm_ex_store"], "Night Var CM / User"),
            compute_mde_row(fd["post_day_orders"], ct["post_day_orders"], "Post-Launch Day Orders / User"),
            compute_mde_row(w16_fd, w16_ct, "Week 16 Night Orders / User (Single Week)"),
        ]
    )

    # 6. Bonus #2: 4-Week Night Demand Forecast + Weekday Seasonality Test
    all_dates = pd.date_range("2026-09-28", "2026-11-22", freq="D")
    total_daily = post_night.groupby("date_ist").size().reindex(all_dates, fill_value=0)
    dow_groups = [total_daily[total_daily.index.day_of_week == d].values for d in range(7)]
    _, p_dow = stats.f_oneway(*dow_groups)
    integrity["weekday_seasonality_anova_p"] = round(float(p_dow), 4)

    fc_frames, fc_metrics = [], []
    f_df, f_m = fit_city_or_total_forecast(total_daily, "All Cities")
    fc_frames.append(f_df)
    fc_metrics.append(f_m)

    for city in ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]:
        c_daily = (
            post_night[post_night["city_clean"] == city]
            .groupby("date_ist")
            .size()
            .reindex(all_dates, fill_value=0)
        )
        c_df, c_m = fit_city_or_total_forecast(c_daily, city)
        fc_frames.append(c_df)
        fc_metrics.append(c_m)

    forecast_df = pd.concat(fc_frames, ignore_index=True)
    forecast_metrics_df = pd.DataFrame(fc_metrics)

    # 7. Save all artifacts
    exp_metrics_df.to_parquet(PROC_DIR / "experiment_metrics.parquet", index=False)
    weekly_df.to_parquet(PROC_DIR / "experiment_weekly_novelty.parquet", index=False)
    mde_df.to_parquet(PROC_DIR / "mde_power.parquet", index=False)
    forecast_df.to_parquet(PROC_DIR / "night_demand_forecast.parquet", index=False)
    forecast_metrics_df.to_parquet(PROC_DIR / "forecast_validation.parquet", index=False)
    with open(PROC_DIR / "experiment_integrity.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("M4 + Bonus #1 & #2 complete!")
    print(json.dumps(integrity, indent=2))
    print("\n--- MDE Power Table (80% / 90% Power) ---")
    print(mde_df.to_string(index=False))
    print("\n--- Forecast Holdout Validation (incl. Plain 14-Day Mean) ---")
    print(forecast_metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()