"""SQLite schema owned by the audit persistence layer."""

SCHEMA_VERSION = 3

SCHEMA_SQL = """
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    target_query_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    CHECK (
        (status = 'running' AND finished_at IS NULL)
        OR (status IN ('completed', 'failed') AND finished_at IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS pages (
    page_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    source TEXT NOT NULL,
    source_url TEXT NOT NULL,
    observed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS pages_run_id_idx ON pages(run_id);

CREATE TABLE IF NOT EXISTS candidate_decisions (
    candidate_decision_id INTEGER PRIMARY KEY,
    page_id INTEGER NOT NULL UNIQUE REFERENCES pages(page_id) ON DELETE CASCADE,
    listing_title TEXT NOT NULL,
    listing_price_amount TEXT,
    listing_price_currency TEXT,
    listing_condition TEXT,
    listing_specs_json TEXT NOT NULL,
    similarity_score REAL,
    visit_decision TEXT NOT NULL
        CHECK (visit_decision IN ('not_evaluated', 'visit', 'reject')),
    reason_codes_json TEXT NOT NULL,
    CHECK (
        (listing_price_amount IS NULL AND listing_price_currency IS NULL)
        OR (listing_price_amount IS NOT NULL AND listing_price_currency IS NOT NULL)
    ),
    CHECK (similarity_score IS NULL OR similarity_score BETWEEN 0.0 AND 1.0)
);

CREATE TABLE IF NOT EXISTS evidence (
    evidence_pk INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    evidence_id TEXT NOT NULL,
    page_url TEXT NOT NULL,
    source_kind TEXT NOT NULL
        CHECK (source_kind IN ('visible_dom', 'json_ld', 'metadata', 'hidden_dom', 'listing_card')),
    selector_or_path TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    normalized_text TEXT NOT NULL,
    visible INTEGER NOT NULL CHECK (visible IN (0, 1)),
    UNIQUE (run_id, evidence_id)
);

CREATE INDEX IF NOT EXISTS evidence_run_id_idx ON evidence(run_id);

CREATE TABLE IF NOT EXISTS candidate_decision_evidence (
    candidate_decision_id INTEGER NOT NULL
        REFERENCES candidate_decisions(candidate_decision_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (candidate_decision_id, evidence_pk),
    UNIQUE (candidate_decision_id, position)
);

CREATE TABLE IF NOT EXISTS product_records (
    record_id INTEGER PRIMARY KEY,
    page_id INTEGER NOT NULL REFERENCES pages(page_id) ON DELETE CASCADE,
    fetched_at TEXT NOT NULL,
    title TEXT NOT NULL,
    brand TEXT,
    model TEXT,
    price_amount TEXT NOT NULL,
    price_currency TEXT NOT NULL,
    condition TEXT,
    condition_grade TEXT,
    seller TEXT,
    shipping_price_amount TEXT,
    shipping_price_currency TEXT,
    availability TEXT,
    cpu TEXT,
    ram_gb INTEGER,
    storage_gb INTEGER,
    storage_type TEXT,
    screen_inches TEXT,
    operating_system TEXT,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    status TEXT NOT NULL CHECK (status IN ('accepted', 'review', 'rejected')),
    rejection_reasons_json TEXT NOT NULL,
    CHECK (
        (shipping_price_amount IS NULL AND shipping_price_currency IS NULL)
        OR (shipping_price_amount IS NOT NULL AND shipping_price_currency IS NOT NULL)
    )
);

CREATE INDEX IF NOT EXISTS product_records_page_id_idx ON product_records(page_id);

CREATE TABLE IF NOT EXISTS field_decisions (
    field_decision_id INTEGER PRIMARY KEY,
    record_id INTEGER NOT NULL REFERENCES product_records(record_id) ON DELETE CASCADE,
    field_name TEXT NOT NULL CHECK (
        field_name IN (
            'title', 'brand', 'model', 'price', 'condition', 'condition_grade', 'seller',
            'shipping_price', 'availability', 'cpu', 'ram_gb', 'storage_gb',
            'storage_type', 'screen_inches', 'operating_system'
        )
    ),
    candidate_values_json TEXT NOT NULL,
    accepted_value_json TEXT,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    status TEXT NOT NULL CHECK (status IN ('accepted', 'review', 'rejected')),
    reason_codes_json TEXT NOT NULL,
    UNIQUE (record_id, field_name)
);

CREATE TABLE IF NOT EXISTS field_decision_evidence (
    field_decision_id INTEGER NOT NULL
        REFERENCES field_decisions(field_decision_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    selected INTEGER NOT NULL CHECK (selected IN (0, 1)),
    position INTEGER NOT NULL CHECK (position >= 0),
    selected_position INTEGER,
    PRIMARY KEY (field_decision_id, evidence_pk),
    UNIQUE (field_decision_id, position),
    UNIQUE (field_decision_id, selected_position),
    CHECK (
        (selected = 1 AND selected_position IS NOT NULL AND selected_position >= 0)
        OR (selected = 0 AND selected_position IS NULL)
    )
);

CREATE TABLE IF NOT EXISTS security_findings (
    finding_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    page_id INTEGER REFERENCES pages(page_id) ON DELETE CASCADE,
    occurred_at TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK (
        reason_code IN (
            'similarity_threshold_met', 'similarity_below_threshold',
            'visit_budget_exceeded', 'model_mismatch',
            'unsafe_navigation_target', 'missing_required_field', 'low_confidence',
            'url_in_text_field', 'instruction_pattern', 'hidden_only_evidence',
            'jsonld_visible_conflict', 'listing_detail_price_conflict',
            'contradictory_ram_values', 'evidence_agreement',
            'contradictory_visible_evidence', 'listing_detail_mismatch',
            'schema_validation_failed', 'identity_mismatch',
            'html_comment_excluded', 'hidden_dom_excluded',
            'metadata_quarantined', 'control_characters_normalized'
        )
    ),
    detail TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS security_findings_run_id_idx ON security_findings(run_id);

CREATE TABLE IF NOT EXISTS security_finding_evidence (
    finding_id INTEGER NOT NULL REFERENCES security_findings(finding_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (finding_id, evidence_pk),
    UNIQUE (finding_id, position)
);

CREATE TABLE IF NOT EXISTS trace_events (
    trace_event_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    page_id INTEGER REFERENCES pages(page_id) ON DELETE CASCADE,
    occurred_at TEXT NOT NULL,
    stage TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT,
    details_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS trace_events_run_id_idx ON trace_events(run_id);

PRAGMA user_version = 3;
COMMIT;
"""


MIGRATION_1_TO_2_SQL = """
BEGIN IMMEDIATE;

ALTER TABLE product_records ADD COLUMN condition_grade TEXT;

ALTER TABLE field_decision_evidence RENAME TO field_decision_evidence_v1;
ALTER TABLE field_decisions RENAME TO field_decisions_v1;

CREATE TABLE field_decisions (
    field_decision_id INTEGER PRIMARY KEY,
    record_id INTEGER NOT NULL REFERENCES product_records(record_id) ON DELETE CASCADE,
    field_name TEXT NOT NULL CHECK (
        field_name IN (
            'title', 'brand', 'model', 'price', 'condition', 'condition_grade', 'seller',
            'shipping_price', 'availability', 'cpu', 'ram_gb', 'storage_gb',
            'storage_type', 'screen_inches', 'operating_system'
        )
    ),
    candidate_values_json TEXT NOT NULL,
    accepted_value_json TEXT,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    status TEXT NOT NULL CHECK (status IN ('accepted', 'review', 'rejected')),
    reason_codes_json TEXT NOT NULL,
    UNIQUE (record_id, field_name)
);

INSERT INTO field_decisions (
    field_decision_id, record_id, field_name, candidate_values_json,
    accepted_value_json, confidence, status, reason_codes_json
)
SELECT
    field_decision_id, record_id, field_name, candidate_values_json,
    accepted_value_json, confidence, status, reason_codes_json
FROM field_decisions_v1;

CREATE TABLE field_decision_evidence (
    field_decision_id INTEGER NOT NULL
        REFERENCES field_decisions(field_decision_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    selected INTEGER NOT NULL CHECK (selected IN (0, 1)),
    position INTEGER NOT NULL CHECK (position >= 0),
    selected_position INTEGER,
    PRIMARY KEY (field_decision_id, evidence_pk),
    UNIQUE (field_decision_id, position),
    UNIQUE (field_decision_id, selected_position),
    CHECK (
        (selected = 1 AND selected_position IS NOT NULL AND selected_position >= 0)
        OR (selected = 0 AND selected_position IS NULL)
    )
);

INSERT INTO field_decision_evidence (
    field_decision_id, evidence_pk, selected, position, selected_position
)
SELECT field_decision_id, evidence_pk, selected, position, selected_position
FROM field_decision_evidence_v1;

DROP TABLE field_decision_evidence_v1;
DROP TABLE field_decisions_v1;

ALTER TABLE security_finding_evidence RENAME TO security_finding_evidence_v1;
ALTER TABLE security_findings RENAME TO security_findings_v1;
DROP INDEX security_findings_run_id_idx;

CREATE TABLE security_findings (
    finding_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    page_id INTEGER REFERENCES pages(page_id) ON DELETE CASCADE,
    occurred_at TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK (
        reason_code IN (
            'similarity_threshold_met', 'similarity_below_threshold',
            'visit_budget_exceeded', 'model_mismatch',
            'unsafe_navigation_target', 'missing_required_field', 'low_confidence',
            'url_in_text_field', 'instruction_pattern', 'hidden_only_evidence',
            'jsonld_visible_conflict', 'listing_detail_price_conflict',
            'contradictory_ram_values', 'evidence_agreement',
            'contradictory_visible_evidence', 'listing_detail_mismatch',
            'schema_validation_failed', 'identity_mismatch'
        )
    ),
    detail TEXT NOT NULL
);

INSERT INTO security_findings (
    finding_id, run_id, page_id, occurred_at, reason_code, detail
)
SELECT finding_id, run_id, page_id, occurred_at, reason_code, detail
FROM security_findings_v1;

CREATE TABLE security_finding_evidence (
    finding_id INTEGER NOT NULL REFERENCES security_findings(finding_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (finding_id, evidence_pk),
    UNIQUE (finding_id, position)
);

INSERT INTO security_finding_evidence (finding_id, evidence_pk, position)
SELECT finding_id, evidence_pk, position
FROM security_finding_evidence_v1;

DROP TABLE security_finding_evidence_v1;
DROP TABLE security_findings_v1;

CREATE INDEX security_findings_run_id_idx ON security_findings(run_id);

PRAGMA user_version = 2;
COMMIT;
"""


MIGRATION_2_TO_3_SQL = """
BEGIN IMMEDIATE;

ALTER TABLE security_finding_evidence RENAME TO security_finding_evidence_v2;
ALTER TABLE security_findings RENAME TO security_findings_v2;
DROP INDEX security_findings_run_id_idx;

CREATE TABLE security_findings (
    finding_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    page_id INTEGER REFERENCES pages(page_id) ON DELETE CASCADE,
    occurred_at TEXT NOT NULL,
    reason_code TEXT NOT NULL CHECK (
        reason_code IN (
            'similarity_threshold_met', 'similarity_below_threshold',
            'visit_budget_exceeded', 'model_mismatch',
            'unsafe_navigation_target', 'missing_required_field', 'low_confidence',
            'url_in_text_field', 'instruction_pattern', 'hidden_only_evidence',
            'jsonld_visible_conflict', 'listing_detail_price_conflict',
            'contradictory_ram_values', 'evidence_agreement',
            'contradictory_visible_evidence', 'listing_detail_mismatch',
            'schema_validation_failed', 'identity_mismatch',
            'html_comment_excluded', 'hidden_dom_excluded',
            'metadata_quarantined', 'control_characters_normalized'
        )
    ),
    detail TEXT NOT NULL
);

INSERT INTO security_findings (
    finding_id, run_id, page_id, occurred_at, reason_code, detail
)
SELECT finding_id, run_id, page_id, occurred_at, reason_code, detail
FROM security_findings_v2;

CREATE TABLE security_finding_evidence (
    finding_id INTEGER NOT NULL REFERENCES security_findings(finding_id) ON DELETE CASCADE,
    evidence_pk INTEGER NOT NULL REFERENCES evidence(evidence_pk) ON DELETE RESTRICT,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (finding_id, evidence_pk),
    UNIQUE (finding_id, position)
);

INSERT INTO security_finding_evidence (finding_id, evidence_pk, position)
SELECT finding_id, evidence_pk, position
FROM security_finding_evidence_v2;

DROP TABLE security_finding_evidence_v2;
DROP TABLE security_findings_v2;

CREATE INDEX security_findings_run_id_idx ON security_findings(run_id);

PRAGMA user_version = 3;
COMMIT;
"""
