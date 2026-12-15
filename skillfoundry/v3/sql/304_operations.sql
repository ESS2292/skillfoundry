CREATE TABLE sf3_operations(
 id TEXT PRIMARY KEY, skill TEXT NOT NULL, scope TEXT NOT NULL, actor TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ('adopt','archive','restore','rollback','retire','import')),
 key TEXT NOT NULL UNIQUE, input_sha TEXT NOT NULL, approval TEXT UNIQUE REFERENCES sf3_approvals(id),
 before_sha TEXT, target_sha TEXT NOT NULL, base_generation INTEGER NOT NULL, target_version INTEGER NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('prepared','saved','swapped','committed','indexed','complete','compensated','needs_review')),
 journal_ref TEXT NOT NULL, checkpoint_oid TEXT, target_oid TEXT, failure_code TEXT,
 started_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL
);
CREATE UNIQUE INDEX sf3_single_op ON sf3_operations(skill) WHERE state NOT IN ('complete','compensated');
CREATE TABLE sf3_receipts(
 operation TEXT PRIMARY KEY REFERENCES sf3_operations(id), skill TEXT NOT NULL, version INTEGER NOT NULL,
 package_sha TEXT NOT NULL, oid TEXT NOT NULL, receipt_sha TEXT NOT NULL, finished_ms INTEGER NOT NULL,
 FOREIGN KEY(skill,version,package_sha) REFERENCES sf3_revisions(skill,version,package_sha)
);
CREATE TABLE sf3_cache(
 namespace TEXT NOT NULL CHECK(namespace IN ('decision','discovery','section')),
 key TEXT NOT NULL, scope TEXT NOT NULL, policy_sha TEXT NOT NULL, catalog_sha TEXT NOT NULL,
 value_json TEXT NOT NULL CHECK(json_valid(value_json)), expires_ms INTEGER NOT NULL,
 PRIMARY KEY(namespace,scope,key)
);
CREATE INDEX sf3_expiry ON sf3_cache(expires_ms);
CREATE TABLE sf3_events(
 seq INTEGER PRIMARY KEY, event_id TEXT NOT NULL UNIQUE, scope TEXT NOT NULL, subject TEXT NOT NULL,
 event_type TEXT NOT NULL, payload_json TEXT NOT NULL CHECK(json_valid(payload_json)), created_ms INTEGER NOT NULL
);
CREATE INDEX sf3_recent ON sf3_events(scope,created_ms,event_type);
