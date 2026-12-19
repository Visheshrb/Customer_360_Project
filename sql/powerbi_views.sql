-- Dashboard tables that match the existing Power BI visual field names.
-- Re-run after new orders and a Customer 360 refresh, then refresh Power BI.

CREATE SCHEMA IF NOT EXISTS ecommerce;

DROP TABLE IF EXISTS ecommerce.forecast_history_and_future;
DROP TABLE IF EXISTS ecommerce.next_3_month_forecast;
DROP TABLE IF EXISTS ecommerce.review_score_distribution;
DROP TABLE IF EXISTS ecommerce.delivery_performance_summary;
DROP TABLE IF EXISTS ecommerce.payment_type_summary;
DROP TABLE IF EXISTS ecommerce.geography_by_state;
DROP TABLE IF EXISTS ecommerce.repeat_customer_summary;
DROP TABLE IF EXISTS ecommerce.customer_segment_summary;
DROP TABLE IF EXISTS ecommerce.category_performance;
DROP TABLE IF EXISTS ecommerce.monthly_revenue;

CREATE TABLE ecommerce.monthly_revenue AS
WITH bounds AS (
    SELECT
        date_trunc('month', min(order_purchase_timestamp))::date AS start_month,
        date_trunc('month', max(order_purchase_timestamp))::date AS end_month
    FROM ecommerce.orders
    WHERE order_status = 'delivered'
),
months AS (
    SELECT generate_series(start_month, end_month, interval '1 month')::date AS month
    FROM bounds
),
agg AS (
    SELECT
        date_trunc('month', o.order_purchase_timestamp)::date AS month,
        round(sum(i.price)::numeric, 2) AS product_revenue,
        round(sum(i.freight_value)::numeric, 2) AS freight_revenue,
        count(DISTINCT o.order_id) AS orders,
        count(*) AS items_sold,
        round(sum(i.price + i.freight_value)::numeric, 2) AS total_revenue
    FROM ecommerce.orders o
    JOIN ecommerce.order_items i ON i.order_id = o.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY 1
)
SELECT
    m.month,
    coalesce(a.product_revenue, 0) AS product_revenue,
    coalesce(a.freight_revenue, 0) AS freight_revenue,
    coalesce(a.orders, 0) AS orders,
    coalesce(a.items_sold, 0) AS items_sold,
    coalesce(a.total_revenue, 0) AS total_revenue
FROM months m
LEFT JOIN agg a USING (month);

CREATE TABLE ecommerce.category_performance AS
SELECT
    coalesce(t.product_category_name_english, p.product_category_name, 'unknown')
        AS product_category_english,
    round(sum(i.price)::numeric, 2) AS product_revenue,
    count(*) AS items_sold,
    count(DISTINCT i.order_id) AS unique_orders,
    avg(i.price) AS average_item_price,
    100.0 * sum(i.price) / nullif(sum(sum(i.price)) OVER (), 0) AS revenue_share_pct
FROM ecommerce.orders o
JOIN ecommerce.order_items i ON i.order_id = o.order_id
JOIN ecommerce.products p ON p.product_id = i.product_id
LEFT JOIN ecommerce.category_translation t
       ON t.product_category_name = p.product_category_name
WHERE o.order_status = 'delivered'
GROUP BY 1;

CREATE TABLE ecommerce.customer_segment_summary AS
SELECT
    customer_segment,
    count(*) AS customers,
    round(sum(monetary)::numeric, 2) AS revenue,
    avg(recency_days) AS avg_recency,
    avg(CASE WHEN is_repeat_customer THEN 1.0 ELSE 0.0 END) AS repeat_rate,
    100.0 * count(*) / nullif(sum(count(*)) OVER (), 0) AS customer_share_pct,
    100.0 * sum(monetary) / nullif(sum(sum(monetary)) OVER (), 0) AS revenue_share_pct,
    100.0 * avg(CASE WHEN is_repeat_customer THEN 1.0 ELSE 0.0 END) AS repeat_rate_pct
FROM ecommerce.customer360_profiles
GROUP BY customer_segment;

CREATE TABLE ecommerce.repeat_customer_summary AS
SELECT
    is_repeat_customer,
    count(*) AS customers,
    round(sum(monetary)::numeric, 2) AS revenue,
    avg(frequency) AS avg_orders,
    avg(monetary) AS avg_spend,
    CASE WHEN is_repeat_customer THEN 'Repeat' ELSE 'One-time' END AS customer_type
FROM ecommerce.customer360_profiles
GROUP BY is_repeat_customer;

CREATE TABLE ecommerce.geography_by_state AS
SELECT
    lower(customer_state) AS customer_state,
    round(sum(monetary)::numeric, 2) AS product_revenue,
    sum(frequency) AS orders,
    count(*) AS customers,
    100.0 * sum(monetary) / nullif(sum(sum(monetary)) OVER (), 0) AS revenue_share_pct
FROM ecommerce.customer360_profiles
GROUP BY lower(customer_state);

CREATE TABLE ecommerce.payment_type_summary AS
SELECT
    pay.payment_type,
    count(DISTINCT pay.order_id) AS orders,
    round(sum(pay.payment_value)::numeric, 2) AS total_payment_value,
    avg(pay.payment_installments) AS avg_installments,
    100.0 * count(DISTINCT pay.order_id)
        / nullif(sum(count(DISTINCT pay.order_id)) OVER (), 0) AS order_share_pct
FROM ecommerce.payments pay
JOIN ecommerce.orders o ON o.order_id = pay.order_id
WHERE o.order_status = 'delivered'
GROUP BY pay.payment_type;

CREATE TABLE ecommerce.delivery_performance_summary AS
WITH delivered AS (
    SELECT
        o.order_id,
        CASE
            WHEN o.order_delivered_customer_date::date > o.order_estimated_delivery_date::date
                THEN 'Late'
            ELSE 'On-time/Early'
        END AS delivery_status,
        avg(r.review_score) AS review_score
    FROM ecommerce.orders o
    LEFT JOIN ecommerce.reviews r ON r.order_id = o.order_id
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
      AND o.order_estimated_delivery_date IS NOT NULL
    GROUP BY o.order_id, 2
)
SELECT
    delivery_status,
    count(*) AS orders,
    avg(review_score) AS avg_review_score,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY review_score) AS median_review_score,
    100.0 * count(*) / nullif(sum(count(*)) OVER (), 0) AS order_share_pct
FROM delivered
GROUP BY delivery_status;

CREATE TABLE ecommerce.review_score_distribution AS
SELECT
    review_score,
    count(*) AS reviews,
    100.0 * count(*) / nullif(sum(count(*)) OVER (), 0) AS share_pct
FROM ecommerce.reviews
GROUP BY review_score;

CREATE TABLE ecommerce.next_3_month_forecast AS
SELECT
    month::date AS month,
    forecast_product_revenue,
    lower_80,
    upper_80,
    model,
    selection_metric
FROM ecommerce.customer360_revenue_forecast;

CREATE TABLE ecommerce.forecast_history_and_future AS
SELECT
    month,
    product_revenue,
    'Actual'::text AS series,
    NULL::numeric AS lower_80,
    NULL::numeric AS upper_80
FROM ecommerce.monthly_revenue
WHERE month >= DATE '2017-01-01'
UNION ALL
SELECT
    month::date AS month,
    forecast_product_revenue AS product_revenue,
    'Forecast'::text AS series,
    lower_80,
    upper_80
FROM ecommerce.customer360_revenue_forecast;
