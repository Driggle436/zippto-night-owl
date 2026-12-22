-- =====================================================================
-- Zippto Night Owl: The 12 Business Questions (DuckDB SQL)
-- Views expected: orders_raw, orders_clean, store_nights, experiment_assignment
-- Definitions:
--   Night        = 00:00 to 03:59:59 IST (is_night = TRUE)
--   Since launch = >= 2026-09-28 00:00:00 IST (since_launch = TRUE)
-- =====================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT
    COUNT(*) AS delivered_orders
FROM orders_clean;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked.
SELECT
    ROW_NUMBER() OVER (ORDER BY SUM(net_gmv) DESC) AS rank,
    city_clean AS city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr,
    ROUND(SUM(net_gmv), 2) AS net_gmv_inr
FROM orders_clean
WHERE since_launch
GROUP BY city_clean
ORDER BY net_gmv_inr DESC;

-- Q3: Share of orders since launch that are night orders (%).
SELECT
    COUNT(*) FILTER (WHERE is_night) AS night_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * COUNT(*) FILTER (WHERE is_night) / COUNT(*), 2) AS night_share_pct
FROM orders_clean
WHERE since_launch;

-- Q4: Average order value (GMV) of night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv_inr
FROM orders_clean
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q5: On-time % (delivered within promised minutes) for night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) FILTER (WHERE on_time) AS on_time_orders,
    COUNT(*) AS total_orders,
    ROUND(100.0 * AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
FROM orders_clean
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q6: Contribution margin per order for night and day orders since launch
-- (includes ALL night-enabled store-nights, including zero-order store-nights).
WITH order_cm AS (
    SELECT
        is_night,
        COUNT(*) AS orders,
        SUM(cm_before_store) AS total_cm_before_store
    FROM orders_clean
    WHERE since_launch
    GROUP BY is_night
),
night_fixed AS (
    SELECT SUM(night_store_cost) AS total_night_store_cost
    FROM store_nights
)
SELECT
    CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS period,
    o.orders,
    ROUND(o.total_cm_before_store / o.orders, 2) AS cm_before_store_inr,
    ROUND(CASE WHEN o.is_night THEN f.total_night_store_cost / o.orders ELSE 0.0 END, 2) AS store_cost_per_order_inr,
    ROUND(
        (o.total_cm_before_store - CASE WHEN o.is_night THEN f.total_night_store_cost ELSE 0.0 END)
        / o.orders,
        2
    ) AS cm_per_order_inr
FROM order_cm o
CROSS JOIN night_fixed f
ORDER BY o.is_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_orders AS (
    SELECT
        city_clean AS city,
        COUNT(*) AS night_orders,
        SUM(cm_before_store) AS total_cm_before_store
    FROM orders_clean
    WHERE since_launch AND is_night
    GROUP BY city_clean
),
city_fixed AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        SUM(night_store_cost) AS total_night_store_cost
    FROM store_nights
    GROUP BY city
)
SELECT
    f.city,
    COALESCE(o.night_orders, 0) AS night_orders,
    f.store_nights,
    ROUND(o.total_cm_before_store / o.night_orders, 2) AS cm_before_store_inr,
    ROUND(f.total_night_store_cost / o.night_orders, 2) AS store_cost_per_order_inr,
    ROUND((o.total_cm_before_store - f.total_night_store_cost) / o.night_orders, 2) AS night_cm_per_order_inr
FROM city_fixed f
LEFT JOIN city_orders o ON f.city = o.city
ORDER BY night_cm_per_order_inr ASC;

-- Q8: Night repeat rate (% of customers with >=1 night order who placed 2+ since launch).
WITH cust_nights AS (
    SELECT
        customer_id,
        COUNT(*) AS night_order_count
    FROM orders_clean
    WHERE since_launch AND is_night
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    COUNT(*) FILTER (WHERE night_order_count >= 2) AS repeat_night_customers,
    ROUND(100.0 * COUNT(*) FILTER (WHERE night_order_count >= 2) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_nights;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch.
SELECT
    CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS period,
    COUNT(*) FILTER (WHERE is_refunded) AS refunded_orders,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv_inr,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
FROM orders_clean
WHERE since_launch
GROUP BY is_night
ORDER BY is_night DESC;

-- Q10: How many duplicate order rows did you remove?
SELECT
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS unique_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed
FROM orders_raw;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) FILTER (WHERE RIGHT(CAST(created_at AS VARCHAR), 1) = 'Z') AS raw_utc_rows,
    COUNT(*) AS total_raw_rows
FROM orders_raw;

-- Q12: Experiment — night orders per assigned user (free_delivery vs control) and % lift.
WITH assigned AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users
    FROM experiment_assignment
    GROUP BY experiment_group
),
night_orders AS (
    SELECT
        experiment_group,
        COUNT(*) AS night_orders
    FROM orders_clean
    WHERE since_launch AND is_night
    GROUP BY experiment_group
),
rates AS (
    SELECT
        a.experiment_group,
        a.assigned_users,
        COALESCE(n.night_orders, 0) AS night_orders,
        1.0 * COALESCE(n.night_orders, 0) / a.assigned_users AS night_orders_per_user
    FROM assigned a
    LEFT JOIN night_orders n ON a.experiment_group = n.experiment_group
)
SELECT
    experiment_group,
    assigned_users,
    night_orders,
    ROUND(night_orders_per_user, 4) AS night_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) OVER ()
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER ()
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER (),
        2
    ) AS lift_pct
FROM rates
ORDER BY experiment_group DESC;