-- Q1: Revenue by plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: Subscribers who never successfully recharged

SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;

-- Q3: Rank subscribers within each city

SELECT
    s.subscriber_id,
    s.city,
    SUM(r.amount_inr) AS total_spending,

    RANK() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC
    ) AS rank_position,

    DENSE_RANK() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC
    ) AS dense_rank_position,

    ROW_NUMBER() OVER (
        PARTITION BY s.city
        ORDER BY SUM(r.amount_inr) DESC, s.subscriber_id
    ) AS row_number_position

FROM subscribers s
INNER JOIN recharges r
    ON s.subscriber_id = r.subscriber_id

WHERE r.status = 'success'

GROUP BY s.subscriber_id, s.city

ORDER BY s.city, row_number_position;

-- Q4: Running total of recharge amounts

SELECT
    subscriber_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total

FROM recharges

WHERE subscriber_id = 'TP00010'
AND status = 'success'

ORDER BY recharge_date, recharge_id;