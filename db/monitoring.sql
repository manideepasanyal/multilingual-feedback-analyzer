-- Monitoring the live service from the database.
-- Run:  docker compose exec -T db psql -U feedback -d feedback < db/monitoring.sql

-- 1. Day-by-day health (view defined in schema.sql).
SELECT * FROM production_daily ORDER BY day DESC, requests DESC LIMIT 14;

-- 2. Drift: is today's traffic still like the traffic the model was evaluated on?
--    Compare the topic mix of live messages with the hand-labelled test set.
WITH live AS (
    SELECT p.topic, count(*)::numeric / sum(count(*)) OVER () AS share
    FROM predictions p JOIN runs r ON r.id = p.run_id AND r.kind = 'production'
    WHERE p.is_relevant GROUP BY p.topic
), evaluated AS (
    SELECT topic, count(*)::numeric / sum(count(*)) OVER () AS share
    FROM human_labels WHERE round = 'main' AND in_core AND is_relevant GROUP BY topic
)
SELECT coalesce(l.topic, e.topic)                         AS topic,
       round(coalesce(e.share, 0), 2)                     AS share_in_test_set,
       round(coalesce(l.share, 0), 2)                     AS share_live,
       round(coalesce(l.share, 0) - coalesce(e.share, 0), 2) AS difference
FROM live l FULL JOIN evaluated e ON e.topic = l.topic
ORDER BY abs(coalesce(l.share, 0) - coalesce(e.share, 0)) DESC;

-- 3. Messages waiting for a person, urgent ones first.
SELECT p.created_at, p.route, p.route_reasons, p.language, p.urgency, left(m.text, 60) AS text
FROM predictions p
JOIN runs r     ON r.id = p.run_id AND r.kind = 'production'
JOIN messages m ON m.id = p.message_id
WHERE p.route IN ('safety_escalation', 'human_review')
ORDER BY p.route = 'safety_escalation' DESC, p.route_reasons LIKE '%high_urgency%' DESC, p.created_at
LIMIT 20;
