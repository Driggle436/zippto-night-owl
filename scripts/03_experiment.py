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
) -> dict:
    """Two-sample Welch t-test with 95% CI on absolute diff and % lift."""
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


def fit_city_or_total_forecast(daily_series: pd.Series, label: str) -> tuple[pd.DataFrame, dict]:
    """Validate damped Holt-Winters on 14-day holdout (W15-W16), then forecast 28 days (W17-W20)."""
    s = daily_series.asfreq("D").fillna(0.0)
    train, test = s.iloc[:42], s.iloc[42:]

    # Baseline: seasonal naive (repeat last 7 training days twice)
    sn_pred = np.tile(train.iloc[-7:].values, 2)
    sn_mae = float(np.mean(np.abs(test.values - sn_pred)))
    sn_mape = float(np.mean(np.abs((test.values - sn_pred) / np.maximum(test.values, 1.0))) * 100.0)

    # Candidate: Holt-Winters additive with damped trend & weekly seasonality
    hw_val = ExponentialSmoothing(
        train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    hw_pred = hw_val.forecast(14).values
    hw_mae = float(np.mean(np.abs(test.values - hw_pred)))
    hw_mape = float(np.mean(np.abs((test.values - hw_pred) / np.maximum(test.values, 1.0))) * 100.0)

    # Refit on all 56 post-launch days for 4-week (28-day) forecast
    hw_full = ExponentialSmoothing(
        s, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7
    ).fit(optimized=True)
    fc_vals = hw_full.forecast(28)
    resid_std = float(np.std(hw_full.resid, ddof=1))

    horizons = np.arange(1, 29)
    # Horizon-expanding normal prediction intervals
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
        "seasonal_naive_mae": round(sn_mae, 2),
        "seasonal_naive_mape_pct": round(sn_mape, 2),
        "hw_damped_mae": round(hw_mae, 2),
        "hw_damped_mape_pct": round(hw_mape, 2),
        "forecast_4wk_total": round(float(fut_df["forecast_orders"].sum()), 1),
        "forecast_4wk_ci95_low": round(float(fut_df["ci95_low"].sum()), 1),
        "forecast_4wk_ci95_high": round(float(fut_df["ci95_high"].sum()), 1),
    }
    return out_df, metrics


def main() -> None:
    orders = pd.read_parquet(PROC_DIR / "orders_clean.parquet")
    exp = pd.read_parquet(PROC_DIR / "experiment_assignment.parquet")
    customers = pd.read_csv(RAW_DIR / "customers.csv")

    pre = orders[~orders["since_launch"]]
    post_night = orders[orders["since_launch"] & orders["is_night"]]
    post_day = orders[orders["since_launch"] & ~orders["is_night"]]

    # ------------------------------------------------------------------
    # 1. Build user-level ITT dataset (ALL 42,000 assigned users)
    # ------------------------------------------------------------------
    u = exp[["customer_id", "experiment_group"]].merge(
        customers[["customer_id", "city", "signup_date"]], on="customer_id", how="left"
    )

    pre_agg = pre.groupby("customer_id").agg(
        pre_orders=("order_id", "count"),
        pre_gmv=("gmv", "sum"),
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
        "pre_orders", "pre_gmv",
        "night_orders", "night_gmv", "night_cm_ex_store",
        "post_day_orders", "post_day_gmv", "post_day_cm",
    ]
    u[num_cols] = u[num_cols].fillna(0.0)
    u["converted_night"] = (u["night_orders"] >= 1).astype(float)
    u["repeat_night_itt"] = (u["night_orders"] >= 2).astype(float)
    u["day_orders_diff"] = u["post_day_orders"] - u["pre_orders"]
    u["day_gmv_diff"] = u["post_day_gmv"] - u["pre_gmv"]

    fd = u[u["experiment_group"] == "free_delivery"]
    ct = u[u["experiment_group"] == "control"]

    # ------------------------------------------------------------------
    # 2. SRM, Covariate Balance & Compliance Checks (M4)
    # ------------------------------------------------------------------
    chi2_srm, p_srm = stats.chisquare([len(fd), len(ct)])
    ct_city = pd.crosstab(u["experiment_group"], u["city"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(ct_city)

    _, p_pre_ord = stats.ttest_ind(fd["pre_orders"], ct["pre_orders"], equal_var=False)
    _, p_pre_gmv = stats.ttest_ind(fd["pre_gmv"], ct["pre_gmv"], equal_var=False)

    # Treatment compliance check on night orders
    pn_fd = post_night[post_night["experiment_group"] == "free_delivery"]
    pn_ct = post_night[post_night["experiment_group"] == "control"]
    compliance_fd_pct = float((pn_fd["delivery_fee"] == 0.0).mean() * 100.0)
    compliance_ct_pct = float((pn_ct["delivery_fee"] == 25.0).mean() * 100.0)
    assert compliance_fd_pct == 100.0 and compliance_ct_pct == 100.0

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
        "compliance_fd_zero_fee_pct": compliance_fd_pct,
        "compliance_ct_25_fee_pct": compliance_ct_pct,
    }

    # ------------------------------------------------------------------
    # 3. Primary ITT, Conditional & Bonus #1 Halo Metrics
    # ------------------------------------------------------------------
    results = [
        # Primary ITT
        welch_metric(fd["converted_night"], ct["converted_night"], "Night Conversion Rate", "Primary ITT", "All 42,000 assigned users"),
        welch_metric(fd["night_orders"], ct["night_orders"], "Night Orders / Assigned User", "Primary ITT", "Matches Q12 (+14.85%)"),
        welch_metric(fd["repeat_night_itt"], ct["repeat_night_itt"], "Night Repeat (2+) / Assigned User", "Primary ITT", "Unconditional ITT repeat rate"),
        welch_metric(fd["night_gmv"], ct["night_gmv"], "Night GMV / Assigned User (INR)", "Primary ITT", "Gross GMV across all assigned users"),
        welch_metric(fd["night_cm_ex_store"], ct["night_cm_ex_store"], "Night CM ex-Store / User (INR)", "Primary ITT", "Variable CM before fixed store cost"),
        # Conditional (flag selection bias!)
        welch_metric(
            fd.loc[fd["night_orders"] >= 1, "night_orders"],
            ct.loc[ct["night_orders"] >= 1, "night_orders"],
            "Night Orders / Night Buyer",
            "Conditional",
            "Conditional on >=1 night order (selection bias caveat)",
        ),
        welch_metric(
            fd.loc[fd["night_orders"] >= 1, "repeat_night_itt"],
            ct.loc[ct["night_orders"] >= 1, "repeat_night_itt"],
            "Night Repeat Rate | Night Buyer",
            "Conditional",
            "Conditional on >=1 night order",
        ),
        welch_metric(
            pn_fd["gmv"],
            pn_ct["gmv"],
            "Night AOV (INR / Order)",
            "Conditional",
            "Order-level AOV (conditional on ordering)",
        ),
        welch_metric(
            pn_fd["cm_before_store"],
            pn_ct["cm_before_store"],
            "Night CM ex-Store / Order (INR)",
            "Conditional",
            "Order-level variable CM (-INR 24.73/order)",
        ),
        # Bonus #1: Daytime Halo (Causal ITT + DiD vs Correlational)
        welch_metric(
            fd["post_day_orders"],
            ct["post_day_orders"],
            "Causal ITT: Post-Launch Day Orders / User",
            "Bonus #1 Halo",
            "Randomized comparison (no significant halo)",
        ),
        welch_metric(
            fd["day_orders_diff"],
            ct["day_orders_diff"],
            "Causal DiD: Day Orders Change (Post - Pre)",
            "Bonus #1 Halo",
            "Difference-in-Differences on randomized arms",
        ),
        welch_metric(
            fd["day_gmv_diff"],
            ct["day_gmv_diff"],
            "Causal DiD: Day GMV Change (Post - Pre, INR)",
            "Bonus #1 Halo",
            "Check alongside order count; marginal vs multiple testing",
        ),
        welch_metric(
            u.loc[u["converted_night"] == 1, "post_day_orders"],
            u.loc[u["converted_night"] == 0, "post_day_orders"],
            "Correlational: Night Buyers vs Day-Only Post Day Orders",
            "Bonus #1 Halo",
            "Non-causal observational comparison",
        ),
        welch_metric(
            u.loc[u["converted_night"] == 1, "day_orders_diff"],
            u.loc[u["converted_night"] == 0, "day_orders_diff"],
            "Correlational DiD: Night Buyers vs Day-Only (Post - Pre)",
            "Bonus #1 Halo",
            "Non-causal DiD (slight negative / flat)",
        ),
    ]
    exp_metrics_df = pd.DataFrame(results)

    # ------------------------------------------------------------------
    # 4. Weekly Novelty Decay Analysis (Weeks 9-16)
    # ------------------------------------------------------------------
    weekly_rows = []
    for w in range(9, 17):
        w_ord = post_night[post_night["week_num"] == w].groupby("customer_id").size()
        w_fd = fd["customer_id"].map(w_ord).fillna(0.0)
        w_ct = ct["customer_id"].map(w_ord).fillna(0.0)
        row = welch_metric(w_fd, w_ct, f"Week {w}", "Weekly Novelty")
        row["week_num"] = w
        row["fd_orders"] = int(w_fd.sum())
        row["ct_orders"] = int(w_ct.sum())
        weekly_rows.append(row)

    weekly_df = pd.DataFrame(weekly_rows)
    # Linear trend test on weekly % lift across Weeks 9-16
    slope, intercept, r_val, p_trend, _ = stats.linregress(
        weekly_df["week_num"], weekly_df["lift_pct"]
    )
    integrity["novelty_lift_slope_pct_per_week"] = round(float(slope), 2)
    integrity["novelty_lift_trend_p_value"] = round(float(p_trend), 4)
    integrity["novelty_lift_r2"] = round(float(r_val**2), 4)

    # ------------------------------------------------------------------
    # 5. Bonus #2: 4-Week Night Demand Forecast (Weeks 17-20)
    # ------------------------------------------------------------------
    all_dates = pd.date_range("2026-09-28", "2026-11-22", freq="D")
    fc_frames = []
    fc_metrics = []

    total_daily = post_night.groupby("date_ist").size().reindex(all_dates, fill_value=0)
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

    # ------------------------------------------------------------------
    # 6. Save all M4 + Bonus artifacts
    # ------------------------------------------------------------------
    exp_metrics_df.to_parquet(PROC_DIR / "experiment_metrics.parquet", index=False)
    weekly_df.to_parquet(PROC_DIR / "experiment_weekly_novelty.parquet", index=False)
    forecast_df.to_parquet(PROC_DIR / "night_demand_forecast.parquet", index=False)
    forecast_metrics_df.to_parquet(PROC_DIR / "forecast_validation.parquet", index=False)

    with open(PROC_DIR / "experiment_integrity.json", "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    print("=" * 72)
    print("M4: EXPERIMENT INTEGRITY & NOVELTY TREND")
    print("=" * 72)
    print(json.dumps(integrity, indent=2))

    print("\n" + "=" * 72)
    print("M4 + BONUS #1: TREATMENT EFFECTS (95% CI & P-VALUES)")
    print("=" * 72)
    print(
        exp_metrics_df[
            ["category", "metric", "free_delivery_mean", "control_mean", "lift_pct", "lift_ci_low_pct", "lift_ci_high_pct", "p_value"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("M4: WEEKLY NOVELTY DECAY (WEEKS 9-16)")
    print("=" * 72)
    print(
        weekly_df[
            ["week_num", "fd_orders", "ct_orders", "free_delivery_mean", "control_mean", "lift_pct", "lift_ci_low_pct", "lift_ci_high_pct", "p_value"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("BONUS #2: 4-WEEK NIGHT DEMAND FORECAST VALIDATION (HOLDOUT: W15-W16)")
    print("=" * 72)
    print(forecast_metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()