-- Schema for messages, human labels, model runs, predictions and metrics.
-- Idempotent: safe to run again (CREATE ... IF NOT EXISTS).
-- Allowed values mirror feedback_analyzer/labels.py; the database refuses anything else.

CREATE TABLE IF NOT EXISTS messages (
    id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    text            text        NOT NULL,
    text_sha256     char(64)    NOT NULL UNIQUE,   -- each text is stored once
    source          text        NOT NULL CHECK (source IN ('germeval', 'airline', 'guardrail_case', 'api')),
    source_row_id   text,                          -- e.g. germeval_test_syn:42
    source_language char(2),                       -- known from the dataset, not predicted
    test_msg_id     text        UNIQUE,            -- T001..T300 for the hand-labelled test set
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS human_labels (
    message_id  bigint  NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    round       text    NOT NULL CHECK (round IN ('main', 'relabel')),
    is_relevant boolean NOT NULL,
    language    char(2) NOT NULL,
    topic       text CHECK (topic IN ('pricing', 'vehicle_condition', 'delays_pickup',
                                      'staff_service', 'booking', 'other')),
    sentiment   text CHECK (sentiment IN ('positive', 'neutral', 'negative')),
    urgency     text CHECK (urgency IN ('low', 'medium', 'high')),
    notes       text,
    in_core     boolean NOT NULL DEFAULT true,     -- part of the 177-message core subset
    PRIMARY KEY (message_id, round),
    -- Same rule as the Pydantic schema: labels exactly when relevant.
    CHECK ((is_relevant AND topic IS NOT NULL AND sentiment IS NOT NULL AND urgency IS NOT NULL)
        OR (NOT is_relevant AND topic IS NULL AND sentiment IS NULL AND urgency IS NULL))
);

CREATE TABLE IF NOT EXISTS runs (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_key     text        NOT NULL UNIQUE,       -- readable id; re-loading a run updates it
    kind        text        NOT NULL CHECK (kind IN ('evaluation', 'production')),
    system      text        NOT NULL CHECK (system IN ('baseline', 'llm')),
    model       text,
    prompt_id   text,
    effort      text,
    sample      integer     NOT NULL DEFAULT 0,
    git_commit  text,                              -- code version that produced the run
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    run_id             bigint  NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    message_id         bigint  NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    is_relevant        boolean,                    -- NULL when classification failed
    language           char(2),
    topic              text CHECK (topic IN ('pricing', 'vehicle_condition', 'delays_pickup',
                                             'staff_service', 'booking', 'other')),
    sentiment          text CHECK (sentiment IN ('positive', 'neutral', 'negative')),
    urgency            text CHECK (urgency IN ('low', 'medium', 'high')),
    summary_en         text,
    safety_concern     boolean,
    confidence         text CHECK (confidence IN ('low', 'medium', 'high')),
    route              text CHECK (route IN ('rejected', 'safety_escalation', 'human_review',
                                             'team_queue_priority', 'team_queue', 'no_action')),
    route_reasons      text,
    error              text,
    attempts           integer,
    latency_ms         integer,
    input_tokens       integer,
    cache_read_tokens  integer,
    cache_write_tokens integer,
    output_tokens      integer,
    cost_usd           numeric(12, 8),
    created_at         timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, message_id)
);
CREATE INDEX IF NOT EXISTS predictions_message_idx ON predictions (message_id);

CREATE TABLE IF NOT EXISTS run_metrics (
    run_id   bigint  NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    field    text    NOT NULL CHECK (field IN ('is_relevant', 'topic', 'sentiment', 'urgency')),
    language text    NOT NULL CHECK (language IN ('all', 'de', 'en')),
    n        integer NOT NULL,
    macro_f1 numeric(5, 4) NOT NULL,
    ci_low   numeric(5, 4),
    ci_high  numeric(5, 4),
    accuracy numeric(5, 4),
    PRIMARY KEY (run_id, field, language)
);

-- Day-by-day health of the live service: volume, failures, routes, latency, cost.
CREATE OR REPLACE VIEW production_daily AS
SELECT date_trunc('day', p.created_at)::date                              AS day,
       r.model, r.prompt_id,
       count(*)                                                          AS requests,
       round(avg((p.error IS NOT NULL)::int), 3)                         AS failure_rate,
       round(avg((p.route = 'human_review')::int), 3)                    AS human_review_share,
       round(avg((p.route = 'safety_escalation')::int), 3)               AS safety_share,
       round(avg((p.language NOT IN ('de', 'en'))::int), 3)              AS other_language_share,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY p.latency_ms)        AS p95_latency_ms,
       round(sum(p.cost_usd) / nullif(count(p.cost_usd), 0) * 1000, 4)   AS usd_per_1000
FROM predictions p
JOIN runs r ON r.id = p.run_id AND r.kind = 'production'
GROUP BY 1, 2, 3;

-- Predictions next to the main human labels: the starting point for most analyses.
CREATE OR REPLACE VIEW prediction_vs_label AS
SELECT r.run_key, r.model, r.prompt_id, m.test_msg_id, m.source_language, m.text,
       h.is_relevant AS label_relevant, p.is_relevant AS pred_relevant,
       h.topic       AS label_topic,    p.topic       AS pred_topic,
       h.sentiment   AS label_sentiment, p.sentiment  AS pred_sentiment,
       h.urgency     AS label_urgency,  p.urgency     AS pred_urgency,
       p.route, p.confidence, p.latency_ms, p.cost_usd
FROM predictions p
JOIN runs r         ON r.id = p.run_id
JOIN messages m     ON m.id = p.message_id
JOIN human_labels h ON h.message_id = m.id AND h.round = 'main';
