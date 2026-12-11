-- Gateway audit tables (docs/contracts.md §7.1).
--
-- Owned jointly: Talha owns getting Postgres healthy in compose and applying this
-- file; the gateway owns what goes into the rows. Applying it twice is safe.
--
-- message_id is the gateway's own id, returned on every /v1/chat response and sent
-- back by /v1/feedback, so no separate request_id is needed.
--
-- message_text is ALWAYS the PII-masked text. Rejaa's trainer masks again before
-- training, but raw customer text must never reach this table in the first place.

CREATE TABLE IF NOT EXISTS audit_log (
    message_id      TEXT PRIMARY KEY,
    session_id      TEXT,
    customer_id     TEXT,
    message_text    TEXT,              -- masked, never raw
    route           TEXT NOT NULL,
    confidence      REAL,              -- the router's top probability
    reason          TEXT,
    masked          BOOLEAN DEFAULT FALSE,
    backend         TEXT,
    model           TEXT,
    router_version  TEXT,
    policy_version  INTEGER,
    latency_ms      INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS feedback (
    message_id      TEXT NOT NULL,
    session_id      TEXT,
    rating          TEXT,              -- 'up' | 'down' | NULL
    corrected_route TEXT,              -- slm | rag | llm | handoff | NULL (never vision)
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS shadow_predictions (
    message_id         TEXT NOT NULL,
    challenger_route   TEXT,
    challenger_version TEXT,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- /v1/audit sorts newest first and filters on route and masked.
CREATE INDEX IF NOT EXISTS audit_log_created_at_idx ON audit_log (created_at DESC);
CREATE INDEX IF NOT EXISTS audit_log_route_idx ON audit_log (route);
-- The handoff queue joins feedback and looks for rows with no correction yet.
CREATE INDEX IF NOT EXISTS feedback_message_id_idx ON feedback (message_id);
CREATE INDEX IF NOT EXISTS shadow_message_id_idx ON shadow_predictions (message_id);
