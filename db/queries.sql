-- Example analyses straight from the database.
-- Run all:  docker compose exec -T db psql -U feedback -d feedback < db/queries.sql

-- 1. Compare runs: quality, cost and latency in one table.
SELECT r.run_key,
       max(m.macro_f1) FILTER (WHERE m.field = 'is_relevant' AND m.language = 'all') AS relevance_f1,
       max(m.macro_f1) FILTER (WHERE m.field = 'topic'       AND m.language = 'all') AS topic_f1,
       max(m.macro_f1) FILTER (WHERE m.field = 'urgency'     AND m.language = 'all') AS urgency_f1,
       round(sum(p.cost_usd) / count(*) * 1000, 3)                                    AS usd_per_1000,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY p.latency_ms)                     AS p95_latency_ms
FROM runs r
JOIN predictions p ON p.run_id = r.id
JOIN run_metrics m ON m.run_id = r.id
WHERE r.sample = 0
GROUP BY r.run_key
ORDER BY topic_f1 DESC;

-- 2. Topic accuracy per language for the main configuration.
SELECT source_language,
       count(*)                                          AS relevant_messages,
       round(avg((label_topic = pred_topic)::int), 2)    AS topic_accuracy
FROM prediction_vs_label
WHERE run_key LIKE 'claude-haiku-5-5 v2-few_shot-% sample=0'
  AND label_relevant
GROUP BY source_language;

-- 3. Most frequent topic confusions (human label -> model) for the main configuration.
SELECT label_topic, pred_topic, count(*) AS n
FROM prediction_vs_label
WHERE run_key LIKE 'claude-haiku-5-5 v2-few_shot-% sample=0'
  AND label_relevant AND label_topic <> pred_topic
GROUP BY label_topic, pred_topic
ORDER BY n DESC
LIMIT 5;

-- 4. Unstable messages: the 5 Haiku runs did not all give the same urgency.
SELECT m.test_msg_id, h.urgency AS label,
       string_agg(p.urgency, ', ' ORDER BY r.sample) AS answers_over_5_runs,
       left(m.text, 70) AS text
FROM predictions p
JOIN runs r         ON r.id = p.run_id AND r.model = 'claude-haiku-5-5' AND r.prompt_id LIKE 'v2-few_shot-%'
JOIN messages m     ON m.id = p.message_id
JOIN human_labels h ON h.message_id = m.id AND h.round = 'main' AND h.is_relevant
GROUP BY m.test_msg_id, h.urgency, m.text
HAVING count(DISTINCT p.urgency) > 1
ORDER BY m.test_msg_id
LIMIT 8;

-- 5. Label noise: how often did the blind re-label change the topic?
SELECT count(*)                                                          AS relabelled,
       round(avg((a.is_relevant = b.is_relevant)::int), 2)               AS same_relevance,
       round(avg((a.topic IS NOT DISTINCT FROM b.topic)::int), 2)        AS same_topic,
       round(avg((a.urgency IS NOT DISTINCT FROM b.urgency)::int), 2)    AS same_urgency
FROM human_labels a
JOIN human_labels b ON b.message_id = a.message_id AND b.round = 'relabel'
WHERE a.round = 'main';
