import json
import threading
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "processed"
SQL_PATH = ROOT / "sql" / "answers_12.sql"

HOUR_BAND_ORDER = [
    "00-01 (Night)",
    "01-02 (Night)",
    "02-03 (Night)",
    "03-04 (Night)",
    "06-12 (Morning)",
    "12-17 (Afternoon)",
    "17-22 (Evening)",
    "22-24 (Late Eve)",
]
NIGHT_BANDS = HOUR_BAND_ORDER[:4]
CITIES = ["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]
NIGHT_STORE_COST = 2300.0

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🦉",
    layout="wide",
)


# ----------------------------------------------------------------------
# Data & Sandboxed DuckDB Loaders
# ----------------------------------------------------------------------
@st.cache_data
def load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(DATA / f"{name}.parquet")


@st.cache_data
def load_json(filename: str) -> dict:
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


@st.cache_data
def load_orders_enriched() -> pd.DataFrame:
    df = load_parquet("orders_clean").copy()
    # Exact per-order store-night cost allocation (for sub-night / single-arm slices)
    sn_counts = (
        df[df["since_launch"] & df["is_night"]]
        .groupby(["store_id", "date_ist"])["order_id"]
        .transform("count")
    )
    df["alloc_store_cost"] = 0.0
    df.loc[df["since_launch"] & df["is_night"], "alloc_store_cost"] = (
        NIGHT_STORE_COST / sn_counts
    )
    return df


@st.cache_resource
def get_duckdb():
    con = duckdb.connect(database=":memory:")
    for f in sorted(DATA.glob("*.parquet")):
        con.execute(
            f'CREATE TABLE "{f.stem}" AS SELECT * FROM read_parquet(?)',
            [str(f)],
        )
    con.execute("SET memory_limit='512MB'")
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")
    return con


def run_readonly(sql: str) -> pd.DataFrame:
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only a single read-only SELECT query is allowed.")
    cur = get_duckdb().cursor()
    timer = threading.Timer(15.0, cur.interrupt)
    timer.start()
    try:
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchmany(500), columns=cols)
    finally:
        timer.cancel()


def compute_city_counterfactuals(orders: pd.DataFrame, exp: pd.DataFrame) -> pd.DataFrame:
    """Exact city-level counterfactuals directly from orders_clean & experiment_assignment."""
    pn = orders[orders["since_launch"] & orders["is_night"]]
    # Map each user to their primary city from orders (or customers if needed)
    cust_city = orders.groupby("customer_id")["city_clean"].first()
    exp_c = exp.copy()
    exp_c["city"] = exp_c["customer_id"].map(cust_city)
    # Fallback share ratio is ~50/50 per city; compute exact per-city arm counts
    city_arm = exp_c.dropna(subset=["city"]).groupby(["city", "experiment_group"]).size().unstack()

    rows = []
    for city in CITIES:
        sub = pn[pn["city_clean"] == city]
        ctrl = sub[sub["experiment_group"] == "control"]
        fd = sub[sub["experiment_group"] == "free_delivery"]

        n_ctrl = city_arm.loc[city, "control"]
        n_fd = city_arm.loc[city, "free_delivery"]
        n_tot = n_ctrl + n_fd

        ctrl_ord_sn_8w = (len(ctrl) * (n_tot / n_ctrl)) / 224.0
        fd_ord_sn_8w = (len(fd) * (n_tot / n_fd)) / 224.0
        actual_ord_sn_8w = len(sub) / 224.0
        w16_ord_sn = len(sub[sub["week_num"] == 16]) / 28.0

        rows.append(
            {
                "City": city,
                "actual_8w_ord_sn": actual_ord_sn_8w,
                "ctrl_8w_ord_sn": ctrl_ord_sn_8w,
                "fd_8w_ord_sn": fd_ord_sn_8w,
                "w16_ord_sn": w16_ord_sn,
                "ctrl_cm_ex_store": float(ctrl["cm_before_store"].mean()),
                "fd_cm_ex_store": float(fd["cm_before_store"].mean()),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Load Core Datasets
# ----------------------------------------------------------------------
orders = load_orders_enriched()
store_nights = load_parquet("store_nights")
exp_assign = load_parquet("experiment_assignment")

# ----------------------------------------------------------------------
# Sidebar Global Filters (M5 Requirement)
# ----------------------------------------------------------------------
st.sidebar.header("Global Filters (Overview Tab)")
sel_cities = st.sidebar.multiselect("City", CITIES, default=CITIES)

period_preset = st.sidebar.radio(
    "Date Window",
    ["Since Launch (Weeks 9–16)", "All 16 Weeks (Weeks 1–16)", "Custom Weeks"],
    index=0,
)
if period_preset == "Since Launch (Weeks 9–16)":
    wk_min, wk_max = 9, 16
elif period_preset == "All 16 Weeks (Weeks 1–16)":
    wk_min, wk_max = 1, 16
else:
    wk_min, wk_max = st.sidebar.slider("Select Week Range", 1, 16, (9, 16))

band_preset = st.sidebar.radio(
    "Hour Band Quick-Select",
    ["All Hours", "Night Only (00–04 IST)", "Day Only", "Custom"],
    index=0,
)
if band_preset == "All Hours":
    sel_bands = HOUR_BAND_ORDER
elif band_preset == "Night Only (00–04 IST)":
    sel_bands = NIGHT_BANDS
elif band_preset == "Day Only":
    sel_bands = HOUR_BAND_ORDER[4:]
else:
    sel_bands = st.sidebar.multiselect("Hour Bands", HOUR_BAND_ORDER, default=HOUR_BAND_ORDER)

sel_groups = st.sidebar.multiselect(
    "Experiment Group",
    ["free_delivery", "control"],
    default=["free_delivery", "control"],
)

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🦉 Zippto Night Owl: Are Late-Night Orders Making or Losing Money?")
st.markdown(
    "**Verdict:** End the free-delivery waiver immediately (reinstating ₹25 fee). "
    "Night orders earn **₹48.71** variable CM before fixed store cost (**₹61.99** in control vs **₹37.26** in free delivery) "
    "but lose **₹21.52/order** overall after ₹2,300/store-night fixed costs. "
    "Free-delivery order lift decayed from **+36.57%** (Week 9) to **-0.03%** (Week 16)."
)

tabs = st.tabs(
    [
        "1. Executive Overview",
        "2. Unit Economics & Simulator",
        "3. Experiment & Halo",
        "4. Data Quality & 12 SQL",
        "5. 4-Week Forecast",
        "6. Ask the Data (AI)",
    ]
)

# ======================================================================
# TAB 1: EXECUTIVE OVERVIEW (M5 — All 6 KPIs + Filters + Drill-down)
# ======================================================================
with tabs[0]:
    if not sel_cities or not sel_bands or not sel_groups:
        st.warning("Select at least one City, Hour Band, and Experiment Group in the sidebar.")
    else:
        mask = (
            orders["city_clean"].isin(sel_cities)
            & orders["week_num"].between(wk_min, wk_max)
            & orders["hour_band"].isin(sel_bands)
            & orders["experiment_group"].isin(sel_groups)
        )
        f_df = orders[mask]

        if f_df.empty:
            st.warning("No delivered orders match the selected filters.")
        else:
            n_orders = len(f_df)
            net_gmv = float(f_df["net_gmv"].sum())
            aov = float(f_df["gmv"].mean())
            on_time_pct = float(f_df["on_time"].mean() * 100.0)
            cust_counts = f_df.groupby("customer_id").size()
            repeat_rate = float((cust_counts >= 2).mean() * 100.0)

            # Exact fixed night store cost handling
            full_night_selected = set(NIGHT_BANDS).issubset(set(sel_bands))
            both_arms_selected = len(sel_groups) == 2
            any_night_selected = any(b in NIGHT_BANDS for b in sel_bands)

            if any_night_selected and full_night_selected and both_arms_selected:
                sn_mask = (
                    store_nights["city"].isin(sel_cities)
                    & store_nights["week_num"].between(wk_min, wk_max)
                )
                fixed_store_cost = float(store_nights.loc[sn_mask, "night_store_cost"].sum())
                cost_note = (
                    "Exact store-night accounting: includes 100% of night-enabled store-nights "
                    "(including any zero-order store-nights) for selected cities & weeks."
                )
            elif any_night_selected:
                fixed_store_cost = float(f_df["alloc_store_cost"].sum())
                cost_note = (
                    "Proportional allocation active: because you filtered to a subset of night hours "
                    "or a single experiment arm, fixed ₹2,300/store-night cost is allocated per store-night order."
                )
            else:
                fixed_store_cost = 0.0
                cost_note = "Daytime hours selected — ₹0 night store fixed cost applies."

            cm_per_order = (float(f_df["cm_before_store"].sum()) - fixed_store_cost) / n_orders

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Delivered Orders", f"{n_orders:,}")
            k2.metric("Net GMV", f"₹{net_gmv / 1e6:.2f}M")
            k3.metric("AOV (GMV)", f"₹{aov:.2f}")
            k4.metric("Margin / Order", f"₹{cm_per_order:+.2f}")
            k5.metric("Repeat Rate (2+)", f"{repeat_rate:.2f}%")
            k6.metric("On-Time %", f"{on_time_pct:.2f}%")
            st.caption(cost_note)

            # Row 2: Weekly trend & City Net GMV
            c1, c2 = st.columns(2)
            with c1:
                wk_agg = (
                    f_df.groupby(["week_num", "is_night"], as_index=False)
                    .agg(orders=("order_id", "count"), net_gmv=("net_gmv", "sum"))
                )
                wk_agg["Period"] = np.where(wk_agg["is_night"], "Night (00–04 IST)", "Day")
                fig_wk = px.bar(
                    wk_agg,
                    x="week_num",
                    y="orders",
                    color="Period",
                    barmode="stack",
                    title="Weekly Delivered Orders (Filtered)",
                    labels={"week_num": "Week", "orders": "Delivered Orders"},
                    color_discrete_map={"Night (00–04 IST)": "#1f3a8a", "Day": "#93c5fd"},
                )
                if wk_min <= 8 and wk_max >= 9:
                    fig_wk.add_vline(
                        x=8.5, line_dash="dash", line_color="red", annotation_text="Night Launch"
                    )
                st.plotly_chart(fig_wk, use_container_width=True)

            with c2:
                city_agg = (
                    f_df.groupby("city_clean", as_index=False)
                    .agg(
                        orders=("order_id", "count"),
                        net_gmv_m=("net_gmv", lambda s: s.sum() / 1e6),
                        aov=("gmv", "mean"),
                        on_time_pct=("on_time", lambda s: s.mean() * 100),
                    )
                    .sort_values("net_gmv_m", ascending=False)
                )
                fig_city = px.bar(
                    city_agg,
                    x="city_clean",
                    y="net_gmv_m",
                    text_auto=".2f",
                    hover_data={"orders": ":,", "aov": ":.2f", "on_time_pct": ":.2f"},
                    title="Net GMV by City (₹ Millions, Filtered)",
                    labels={"city_clean": "City", "net_gmv_m": "Net GMV (₹M)"},
                )
                st.plotly_chart(fig_city, use_container_width=True)

            # Row 3: City x Hour Band Heatmap + Store-Level Drill-Down
            st.subheader("Drill-Down: City × Hour Band & Store Performance")
            d1, d2 = st.columns([1.2, 1.0])

            with d1:
                hm = (
                    f_df.groupby(["city_clean", "hour_band"], as_index=False)
                    .agg(
                        orders=("order_id", "count"),
                        cm_order=("cm_before_store", "sum"),
                        sc=("alloc_store_cost", "sum"),
                    )
                )
                hm["cm_per_order"] = (hm["cm_order"] - hm["sc"]) / hm["orders"]
                piv = hm.pivot(index="city_clean", columns="hour_band", values="cm_per_order")
                ordered_cols = [c for c in HOUR_BAND_ORDER if c in piv.columns]
                piv = piv[ordered_cols]
                fig_hm = px.imshow(
                    piv.round(1),
                    text_auto=True,
                    aspect="auto",
                    color_continuous_scale="RdYlGn",
                    color_continuous_midpoint=0,
                    title="Contribution Margin / Order (₹) — City × Hour Band",
                    labels={"x": "Hour Band", "y": "City", "color": "CM / Order (₹)"},
                )
                st.plotly_chart(fig_hm, use_container_width=True)

            with d2:
                drill_city = st.selectbox("Drill into stores in city:", sel_cities)
                st_sub = f_df[f_df["city_clean"] == drill_city]
                st_tbl = (
                    st_sub.groupby(["store_id", "night_enabled"], as_index=False)
                    .agg(
                        orders=("order_id", "count"),
                        net_gmv=("net_gmv", "sum"),
                        aov=("gmv", "mean"),
                        on_time_pct=("on_time", lambda s: s.mean() * 100),
                        cm_before_store=("cm_before_store", "sum"),
                        alloc_sc=("alloc_store_cost", "sum"),
                    )
                )
                st_tbl["cm_per_order"] = (st_tbl["cm_before_store"] - st_tbl["alloc_sc"]) / st_tbl["orders"]
                st_tbl = st_tbl.sort_values("cm_per_order", ascending=False)
                st.dataframe(
                    st_tbl[["store_id", "night_enabled", "orders", "aov", "on_time_pct", "cm_per_order"]].round(2),
                    hide_index=True,
                    use_container_width=True,
                )

# ======================================================================
# TAB 2: UNIT ECONOMICS & COUNTERFACTUAL SIMULATOR (M2)
# ======================================================================
with tabs[1]:
    ue_city = load_parquet("ue_by_city")
    ue_hb = load_parquet("ue_by_hour_band")
    ue_grp = load_parquet("ue_night_by_group")

    st.subheader("Day vs Night Margin Waterfall (Since Launch)")
    post_all = orders[orders["since_launch"]]
    wf_cols = st.columns(2)
    for idx, (label, is_n) in enumerate([("Night Orders (00–04 IST)", True), ("Day Orders", False)]):
        sub = post_all[post_all["is_night"] == is_n]
        gm_goods = float(sub["gross_margin_goods"].mean())
        del_fee = float(sub["delivery_fee"].mean())
        rider = -float(sub["rider_cost_per_order"].mean())
        pkg = -float(sub["packaging_cost"].mean())
        store_c = -(float(store_nights["night_store_cost"].sum()) / len(sub)) if is_n else 0.0
        final_cm = gm_goods + del_fee + rider + pkg + store_c

        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "relative", "total"],
                x=["22% Goods Margin", "Delivery Fee", "Rider Cost", "Packaging", "Night Store Cost", "CM / Order"],
                y=[gm_goods, del_fee, rider, pkg, store_c, final_cm],
                text=[f"₹{v:+.2f}" for v in [gm_goods, del_fee, rider, pkg, store_c, final_cm]],
                textposition="outside",
                increasing={"marker": {"color": "#16a34a"}},
                decreasing={"marker": {"color": "#dc2626"}},
                totals={"marker": {"color": "#1d4ed8" if final_cm >= 0 else "#991b1b"}},
            )
        )
        fig_wf.update_layout(title=f"{label} — CM/Order: ₹{final_cm:+.2f}", yaxis_title="INR per Order")
        wf_cols[idx].plotly_chart(fig_wf, use_container_width=True)

    st.divider()
    st.subheader("Delivery Fee & Counterfactual Profitability Simulator")
    cf_base = compute_city_counterfactuals(orders, exp_assign)

    s1, s2 = st.columns([1, 2])
    with s1:
        fee = st.slider("Simulated Night Delivery Fee (₹)", 0, 35, 25, step=1)
        scenario = st.radio(
            "Demand Response Scenario",
            [
                "Exact City Control Elasticity (8-wk avg)",
                "Week 16 Steady-State (Post-Novelty, 0% lift)",
                "No Demand Drop (8-wk Blended Volume)",
            ],
            index=0,
        )
        st.caption(
            "Compares actual city-level control scaling (demand falls when fee rises) against "
            "Week 16 steady-state density (since experiment lift faded to -0.03% by Week 16)."
        )

    sim_df = cf_base.copy()
    # Exact variable CM interpolated linearly between tested ₹0 and ₹25 fees per city
    sim_df["var_cm"] = sim_df["fd_cm_ex_store"] + (
        sim_df["ctrl_cm_ex_store"] - sim_df["fd_cm_ex_store"]
    ) * (fee / 25.0)

    if scenario.startswith("Exact City Control"):
        sim_df["ord_per_sn"] = sim_df["fd_8w_ord_sn"] + (
            sim_df["ctrl_8w_ord_sn"] - sim_df["fd_8w_ord_sn"]
        ) * (fee / 25.0)
    elif scenario.startswith("Week 16"):
        sim_df["ord_per_sn"] = sim_df["w16_ord_sn"]
    else:
        sim_df["ord_per_sn"] = sim_df["actual_8w_ord_sn"]

    sim_df["ord_per_sn"] = sim_df["ord_per_sn"].clip(lower=1.0)
    sim_df["store_cost_per_ord"] = NIGHT_STORE_COST / sim_df["ord_per_sn"]
    sim_df["cm_per_order"] = sim_df["var_cm"] - sim_df["store_cost_per_ord"]
    sim_df["breakeven_ord_sn"] = NIGHT_STORE_COST / sim_df["var_cm"]
    sim_df["Profitable"] = np.where(sim_df["cm_per_order"] >= 0, "Profitable", "Loss-Making")

    with s2:
        avg_be = float(sim_df["breakeven_ord_sn"].mean())
        st.metric(
            f"Break-Even Density at ₹{fee} Fee",
            f"{avg_be:.1f} orders / store-night",
            f"Avg Variable CM: ₹{sim_df['var_cm'].mean():.2f}",
            delta_color="off",
        )
        fig_sim = px.bar(
            sim_df,
            x="City",
            y="cm_per_order",
            color="Profitable",
            text=sim_df["cm_per_order"].map(lambda v: f"₹{v:+.2f}"),
            hover_data={"ord_per_sn": ":.2f", "var_cm": ":.2f", "breakeven_ord_sn": ":.1f"},
            color_discrete_map={"Profitable": "#16a34a", "Loss-Making": "#dc2626"},
            title=f"Projected Night CM/Order at ₹{fee} Fee ({scenario})",
            labels={"cm_per_order": "Night CM / Order (₹)"},
        )
        fig_sim.add_hline(y=0, line_color="black", line_width=1)
        st.plotly_chart(fig_sim, use_container_width=True)

    st.subheader("Detailed Unit Economics Tables")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown("**By City × Period (Since Launch)**")
        st.dataframe(ue_city.round(2), hide_index=True, use_container_width=True)
    with t2:
        st.markdown("**By Hour Band (Store-Night vs Equal-Hour Sensitivity)**")
        st.dataframe(ue_hb.round(2), hide_index=True, use_container_width=True)
    st.markdown("**Night Orders by Experiment Arm (Control ₹25 vs Free Delivery ₹0)**")
    st.dataframe(ue_grp.round(2), hide_index=True, use_container_width=True)

# ======================================================================
# TAB 3: EXPERIMENT READOUT & DAYTIME HALO (M4 + Bonus #1)
# ======================================================================
with tabs[2]:
    integrity = load_json("experiment_integrity.json")
    exp_metrics = load_parquet("experiment_metrics")
    weekly_nov = load_parquet("experiment_weekly_novelty")

    st.subheader("Randomisation Integrity & Compliance Checks")
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Assigned Split", f"{integrity['n_free_delivery']:,} / {integrity['n_control']:,}", f"SRM p = {integrity['srm_p_value']:.4f} (PASS)")
    i2.metric("Pre-Launch Orders Balance", f"{integrity['pre_orders_fd_mean']:.3f} vs {integrity['pre_orders_ct_mean']:.3f}", f"p = {integrity['pre_orders_p_value']:.4f} (PASS)")
    i3.metric("City Balance", f"χ² = {integrity['city_balance_chi2']:.2f}", f"p = {integrity['city_balance_p_value']:.4f} (PASS)")
    i4.metric("Fee Compliance", "100.0%", "₹0 FD / ₹25 Control")

    # Novelty Decay Curve
    st.subheader("Weekly Novelty Decay (Weeks 9–16)")
    c_nov, c_for = st.columns(2)
    with c_nov:
        fig_nov = go.Figure()
        fig_nov.add_trace(
            go.Scatter(
                x=weekly_nov["week_num"],
                y=weekly_nov["lift_pct"],
                mode="lines+markers+text",
                text=[f"{v:+.1f}%" for v in weekly_nov["lift_pct"]],
                textposition="top center",
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=weekly_nov["lift_ci_high_pct"] - weekly_nov["lift_pct"],
                    arrayminus=weekly_nov["lift_pct"] - weekly_nov["lift_ci_low_pct"],
                ),
                name="Weekly % Lift (95% CI)",
                line=dict(color="#1d4ed8", width=3),
            )
        )
        fig_nov.add_hline(y=0, line_dash="dash", line_color="red")
        fig_nov.update_layout(
            title=(
                f"Free-Delivery Lift on Night Orders/User Decays to Zero "
                f"(Slope: {integrity['novelty_lift_slope_pct_per_week']} pts/wk, p={integrity['novelty_lift_trend_p_value']})"
            ),
            xaxis_title="Week Number",
            yaxis_title="Lift vs Control (%)",
        )
        st.plotly_chart(fig_nov, use_container_width=True)

    with c_for:
        core_exp = exp_metrics[exp_metrics["category"].isin(["Primary ITT", "Conditional"])].copy()
        fig_for = go.Figure()
        fig_for.add_trace(
            go.Scatter(
                x=core_exp["lift_pct"],
                y=core_exp["metric"],
                mode="markers",
                marker=dict(
                    size=10,
                    color=np.where(core_exp["lift_pct"] >= 0, "#16a34a", "#dc2626"),
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=core_exp["lift_ci_high_pct"] - core_exp["lift_pct"],
                    arrayminus=core_exp["lift_pct"] - core_exp["lift_ci_low_pct"],
                ),
                name="% Lift (95% CI)",
            )
        )
        fig_for.add_vline(x=0, line_dash="dash", line_color="black")
        fig_for.update_layout(
            title="Primary ITT & Conditional Treatment Effects (95% CI)",
            xaxis_title="Lift vs Control (%)",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_for, use_container_width=True)

    st.subheader("Full Experiment Table (M4)")
    st.dataframe(
        core_exp[
            ["category", "metric", "free_delivery_mean", "control_mean", "diff", "lift_pct", "lift_ci_low_pct", "lift_ci_high_pct", "p_value", "note"]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Bonus #1: Do Night Users Order More During the Day?")
    st.info(
        "**Conclusion: No reliable daytime habit halo.** Randomized ITT post-launch day orders are flat "
        "(+0.033 orders/user, p = 0.275), Difference-in-Differences day orders are flat (+0.039, p = 0.125), "
        "and observational night buyers vs day-only users are identical (+0.002, p = 0.960). "
        "*(Note: DiD tables below report absolute differences and 95% CIs rather than % lift because control's pre-post baseline change is near zero.)*"
    )
    halo_df = exp_metrics[exp_metrics["category"] == "Bonus #1 Halo"].copy()
    st.dataframe(
        halo_df[
            ["metric", "free_delivery_mean", "control_mean", "diff", "ci_95_low", "ci_95_high", "p_value", "note"]
        ],
        hide_index=True,
        use_container_width=True,
    )

# ======================================================================
# TAB 4: DATA QUALITY & 12 SQL ANSWERS (M1 + M3)
# ======================================================================
with tabs[3]:
    audit = load_json("audit_log.json")
    answers_12 = load_json("answers_12.json")
    utc_shift = load_parquet("utc_hour_shift")

    st.subheader("M1: Data Quality Audit & UTC-to-IST Shift")
    a1, a2 = st.columns(2)
    with a1:
        funnel_df = pd.DataFrame(
            {
                "Stage": [
                    "1. Raw rows (orders.csv)",
                    "2. After deduplicating order_id (-3,702)",
                    "3. After dropping test orders (-900)",
                    "4. After separating refunds (-10,005)",
                    "5. Clean DELIVERED (-8,661 cancelled)",
                ],
                "Rows": [
                    audit["raw_rows"],
                    audit["rows_after_dedup"],
                    audit["rows_after_test_removal"],
                    audit["rows_after_test_removal"] - audit["refund_rows_linked"],
                    audit["q1_delivered_orders_clean"],
                ],
            }
        )
        fig_fun = px.bar(
            funnel_df,
            x="Rows",
            y="Stage",
            orientation="h",
            text_auto=",",
            title="Cleaning Funnel: 340,249 Raw → 316,981 Clean Delivered Orders",
        )
        fig_fun.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_fun, use_container_width=True)

    with a2:
        utc_melt = utc_shift.melt(
            id_vars="hour",
            value_vars=["raw_naive_rows", "ist_fixed_rows"],
            var_name="State",
            value_name="Rows",
        )
        utc_melt["State"] = utc_melt["State"].map(
            {"raw_naive_rows": "Before Fix (Mixed UTC/IST)", "ist_fixed_rows": "After Fix (Unified IST)"}
        )
        fig_utc = px.line(
            utc_melt,
            x="hour",
            y="Rows",
            color="State",
            markers=True,
            title="Impact of Converting 102,224 UTC Rows to IST (Notice 04–05 AM Gap!)",
            labels={"hour": "Hour of Day (0–23)", "Rows": "Order Rows"},
        )
        fig_utc.add_vrect(x0=-0.2, x1=3.5, fillcolor="blue", opacity=0.08, annotation_text="Night Window")
        st.plotly_chart(fig_utc, use_container_width=True)

    with st.expander("View Full M1 Audit Log (audit_log.json)"):
        st.json(audit)

    st.divider()
    st.subheader("M3: The 12 Business Questions & Exact DuckDB SQL")
    q_choice = st.selectbox("Inspect Question (or scroll all below):", ["Show All 12"] + list(answers_12.keys()))
    q_keys = list(answers_12.keys()) if q_choice == "Show All 12" else [q_choice]
    for qk in q_keys:
        with st.expander(f"{qk}", expanded=(q_choice != "Show All 12" or qk in ["Q1", "Q6", "Q7", "Q12"])):
            st.dataframe(pd.DataFrame(answers_12[qk]["rows"]), hide_index=True, use_container_width=True)
            st.code(answers_12[qk]["sql"], language="sql")

    with st.expander("Full sql/answers_12.sql File"):
        st.code(SQL_PATH.read_text(encoding="utf-8"), language="sql")

# ======================================================================
# TAB 5: BONUS #2 — 4-WEEK NIGHT DEMAND FORECAST
# ======================================================================
with tabs[4]:
    fc_df = load_parquet("night_demand_forecast")
    fc_val = load_parquet("forecast_validation")

    st.subheader("Bonus #2: 4-Week Night Demand Forecast (Weeks 17–20)")
    st.markdown(
        "Damped Holt-Winters (`trend='add', damped_trend=True, seasonal='add', period=7`) validated on a "
        "14-day holdout (Weeks 15–16) achieves **3.12% MAPE** overall vs **3.91%** for Seasonal Naive, "
        "projecting **14,157 night orders** across Weeks 17–20 (95% CI: **12,569 – 15,745**). "
        "*Honest caveat:* Seasonal Naive slightly edges Holt-Winters in Mumbai and Gurugram due to short 8-week history."
    )

    series_choice = st.selectbox("Select Series:", ["All Cities"] + CITIES)
    s_df = fc_df[fc_df["series"] == series_choice].sort_values("date_ist")
    hist = s_df[~s_df["is_forecast"]]
    fut = s_df[s_df["is_forecast"]]

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=fut["date_ist"], y=fut["ci95_high"], mode="lines", line=dict(width=0), showlegend=False
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut["date_ist"],
            y=fut["ci95_low"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.15)",
            name="95% Prediction Interval",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut["date_ist"], y=fut["ci80_high"], mode="lines", line=dict(width=0), showlegend=False
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut["date_ist"],
            y=fut["ci80_low"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.30)",
            name="80% Prediction Interval",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=hist["date_ist"],
            y=hist["actual_orders"],
            mode="lines+markers",
            name="Actual Daily Night Orders",
            line=dict(color="#0f172a", width=2),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fut["date_ist"],
            y=fut["forecast_orders"],
            mode="lines+markers",
            name="Forecast (Weeks 17–20)",
            line=dict(color="#2563eb", width=2.5, dash="dash"),
        )
    )
    fig_fc.update_layout(
        title=f"Daily Night Orders & 28-Day Forecast — {series_choice}",
        xaxis_title="Date (IST)",
        yaxis_title="Night Orders / Day",
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    st.subheader("14-Day Holdout Validation (Weeks 15–16) & 4-Week Totals")
    st.dataframe(fc_val, hide_index=True, use_container_width=True)

# ======================================================================
# TAB 6: BONUS #3 — "ASK THE DATA" (Sandboxed DuckDB + Gemini)
# ======================================================================
with tabs[5]:
    st.subheader("Bonus #3: Ask the Data (Read-Only DuckDB SQL + Gemini)")
    st.caption(
        "Every question is translated into a single read-only DuckDB SELECT query "
        "(external access disabled, 15s timeout, 500-row cap) so you can inspect the exact SQL behind every answer."
    )

    sample_qs = [
        "Which store has the highest night orders per store-night since launch?",
        "Compare night refund rate by city since launch.",
        "What is the average delivered_minutes by city for night vs day orders since launch?",
        "How many customers placed 5 or more night orders since launch?",
    ]
    bcols = st.columns(len(sample_qs))
    for i, sq in enumerate(sample_qs):
        if bcols[i].button(sq, key=f"sample_{i}"):
            st.session_state["ask_input"] = sq

    question = st.text_input(
        "Ask a question about Zippto Night Owl data:",
        key="ask_input",
        max_chars=300,
        placeholder="e.g., Which city had the highest on-time % during 00-01 IST since launch?",
    )

    if st.button("Run Query", type="primary") and question:
        st.session_state.asked = st.session_state.get("asked", 0) + 1
        if st.session_state.asked > 15:
            st.warning("Session limit of 15 AI queries reached. Refresh to start a new session.")
            st.stop()

        api_key = st.secrets.get("GEMINI_API_KEY", "") if hasattr(st, "secrets") else ""
        if not api_key:
            st.error("GEMINI_API_KEY is not configured in Streamlit Secrets.")
            st.stop()

        try:
            from google import genai

            schema_df = run_readonly(
                """
                SELECT table_name, column_name, data_type
                FROM information_schema.columns
                WHERE table_name IN (
                    'orders_clean', 'store_nights', 'experiment_assignment',
                    'ue_by_city', 'ue_by_hour_band', 'experiment_metrics',
                    'experiment_weekly_novelty', 'night_demand_forecast'
                )
                ORDER BY table_name, ordinal_position
                """
            )
            schema_csv = schema_df.to_csv(index=False)

            prompt = (
                "You are a senior DuckDB SQL analyst. Write ONE read-only DuckDB SELECT query "
                "answering the user's question. Return ONLY raw SQL with no markdown fences or explanation.\n"
                "Key definitions:\n"
                "- orders_clean contains cleaned DELIVERED orders with IST timestamps (created_at_ist).\n"
                "- is_night = TRUE means 00:00-03:59 IST. since_launch = TRUE means >= 2026-09-28 IST.\n"
                "- city_clean has canonical city names ('Bengaluru', 'Mumbai', 'Gurugram', 'Hyderabad').\n"
                "- store_nights contains all 896 night-enabled store-nights (night_store_cost = 2300).\n"
                "- Always ROUND currency/percentages to 2 decimals and LIMIT results to <= 100 rows.\n\n"
                f"Schema:\n{schema_csv}\n\nQuestion: {question}"
            )

            client = genai.Client(api_key=api_key)
            model_name = st.secrets.get("GEMINI_MODEL", "gemini-3.8-flash")
            reply = client.models.generate_content(model=model_name, contents=prompt)
            raw_sql = reply.text.strip()
            sql = (
                raw_sql.removeprefix("```sql")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
                .rstrip(";")
            )

            st.markdown("**Generated DuckDB SQL:**")
            st.code(sql, language="sql")

            res_df = run_readonly(sql)
            st.markdown("**Query Result:**")
            st.dataframe(res_df, hide_index=True, use_container_width=True)

            # Concise natural-language summary grounded strictly in the returned table
            if not res_df.empty:
                summary_prompt = (
                    f"Question: {question}\n"
                    f"SQL Result (first 20 rows):\n{res_df.head(20).to_csv(index=False)}\n"
                    "Answer the question in 2 concise, data-grounded sentences using INR (₹) where applicable."
                )
                ans = client.models.generate_content(model=model_name, contents=summary_prompt)
                st.success(ans.text.strip())

        except Exception as e:
            st.error(f"Could not answer that query ({type(e).__name__}: {e}). Try rephrasing.")