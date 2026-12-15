CREATE TABLE sf3_evaluations(
 id TEXT PRIMARY KEY, skill TEXT NOT NULL, scope TEXT NOT NULL, actor TEXT NOT NULL, run_id TEXT NOT NULL,
 request_key TEXT NOT NULL, input_sha TEXT NOT NULL, candidate_sha TEXT NOT NULL, baseline_sha TEXT NOT NULL,
 policy_sha TEXT NOT NULL, suite_sha TEXT NOT NULL, profile TEXT NOT NULL, judge TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('queued','running','pass','fail','incomplete','unproven')),
 hard_checks_json TEXT NOT NULL CHECK(json_valid(hard_checks_json)),
 n_pairs INTEGER NOT NULL DEFAULT 0 CHECK(n_pairs>=0),
 baseline REAL CHECK(baseline BETWEEN 0 AND 100), candidate REAL CHECK(candidate BETWEEN 0 AND 100),
 gain_low REAL, critical INTEGER NOT NULL DEFAULT 0 CHECK(critical>=0),
 started_ms INTEGER NOT NULL, finished_ms INTEGER, UNIQUE(scope, actor, request_key),
 CHECK(status<>'pass' OR (n_pairs>=30 AND critical=0 AND gain_low IS NOT NULL AND gain_low>0
 AND baseline IS NOT NULL AND candidate IS NOT NULL AND candidate>baseline AND finished_ms IS NOT NULL))
);
CREATE TABLE sf3_trials(
 evaluation TEXT NOT NULL REFERENCES sf3_evaluations(id), case_id TEXT NOT NULL, arm TEXT NOT NULL,
 repeat INTEGER NOT NULL CHECK(repeat>=1), provenance TEXT NOT NULL CHECK(provenance IN ('observed','curated','synthetic')),
 split TEXT NOT NULL CHECK(split IN ('train','dev','holdout','release')),
 grade REAL CHECK(grade BETWEEN 0 AND 1), verified INTEGER NOT NULL CHECK(verified IN (0,1)),
 metrics_json TEXT NOT NULL CHECK(json_valid(metrics_json)), artifact_sha TEXT, reviewer_ref TEXT,
 PRIMARY KEY(evaluation,case_id,arm,repeat),
 CHECK(split<>'release' OR (provenance<>'synthetic' AND reviewer_ref IS NOT NULL)),
 CHECK(verified=0 OR (grade IS NOT NULL AND artifact_sha IS NOT NULL))
);
CREATE TABLE sf3_approvals(
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL, skill TEXT NOT NULL, package_sha TEXT NOT NULL,
 baseline_sha TEXT NOT NULL, scope TEXT NOT NULL, policy_sha TEXT NOT NULL,
 evaluation TEXT NOT NULL REFERENCES sf3_evaluations(id), reviewer TEXT NOT NULL,
 issued_ms INTEGER NOT NULL, expires_ms INTEGER NOT NULL, revoked_ms INTEGER,
 CHECK(expires_ms>issued_ms), UNIQUE(run_id,skill,package_sha,scope,evaluation)
);
CREATE INDEX sf3_evidence ON sf3_evaluations(skill,candidate_sha,profile,status);
