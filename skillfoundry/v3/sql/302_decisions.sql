CREATE TABLE sf3_decisions(
 id TEXT PRIMARY KEY, workspace TEXT NOT NULL, request_key TEXT NOT NULL, input_sha TEXT NOT NULL,
 actor TEXT NOT NULL, model TEXT NOT NULL, policy_sha TEXT NOT NULL, catalog_sha TEXT NOT NULL,
 query_id INTEGER REFERENCES query_log(id), intent_clean TEXT NOT NULL, constraints_json TEXT NOT NULL CHECK(json_valid(constraints_json)),
 action TEXT NOT NULL CHECK(action IN ('select','compose','abstain','clarify','block','pending')),
 reason TEXT NOT NULL, budget INTEGER NOT NULL CHECK(budget>=0), created_ms INTEGER NOT NULL,
 response_json TEXT NOT NULL CHECK(json_valid(response_json)), UNIQUE(workspace,actor,request_key)
);
CREATE TABLE sf3_items(
 decision TEXT NOT NULL REFERENCES sf3_decisions(id), skill TEXT NOT NULL, version INTEGER NOT NULL, package_sha TEXT NOT NULL,
 ordinal INTEGER NOT NULL CHECK(ordinal>=0), chosen INTEGER NOT NULL CHECK(chosen IN (0,1)), cost INTEGER NOT NULL CHECK(cost>=0),
 PRIMARY KEY(decision,skill), UNIQUE(decision,ordinal),
 FOREIGN KEY(skill,version,package_sha) REFERENCES sf3_revisions(skill,version,package_sha)
);
CREATE TABLE sf3_results(
 id TEXT PRIMARY KEY, decision TEXT NOT NULL, skill TEXT NOT NULL, key TEXT NOT NULL, input_sha TEXT NOT NULL,
 legacy_id INTEGER UNIQUE REFERENCES outcome_log(id),
 disposition TEXT NOT NULL CHECK(disposition IN ('worked','wrong_match','used_and_failed')),
 cause TEXT CHECK(cause IN ('retrieval','instructions','model','tool','dependency','permission','environment','other')),
 evidence_sha TEXT, verified INTEGER NOT NULL CHECK(verified IN (0,1)), latency_ms INTEGER NOT NULL CHECK(latency_ms>=0),
 tokens INTEGER NOT NULL CHECK(tokens>=0), created_ms INTEGER NOT NULL,
 CHECK(verified=0 OR length(coalesce(evidence_sha,''))=64),
 UNIQUE(decision,skill), UNIQUE(decision,key), FOREIGN KEY(decision,skill) REFERENCES sf3_items(decision,skill)
);
CREATE TABLE sf3_lessons(
 id TEXT PRIMARY KEY, workspace TEXT NOT NULL, signature TEXT NOT NULL, source_result TEXT REFERENCES sf3_results(id),
 redacted_json TEXT NOT NULL CHECK(json_valid(redacted_json)), shared_scope TEXT,
 approval_ref TEXT, created_ms INTEGER NOT NULL, UNIQUE(workspace,signature),
 CHECK(shared_scope IS NULL OR approval_ref IS NOT NULL)
);
CREATE INDEX sf3_lookup ON sf3_decisions(workspace,actor,model,created_ms);
CREATE INDEX sf3_usage ON sf3_items(skill,version,chosen);
