CREATE TABLE sf3_revisions(
 skill TEXT NOT NULL, version INTEGER NOT NULL CHECK(version>0),
 package_sha TEXT NOT NULL CHECK(length(package_sha)=64),
 entry_sha TEXT NOT NULL CHECK(length(entry_sha)=64),
 git_oid TEXT NOT NULL, object_ref TEXT NOT NULL, source_revision TEXT,
 manifest_json TEXT NOT NULL CHECK(json_valid(manifest_json)),
 created_ms INTEGER NOT NULL, PRIMARY KEY(skill,version), UNIQUE(skill,version,package_sha)
);
CREATE TABLE sf3_heads(
 skill TEXT PRIMARY KEY, version INTEGER NOT NULL, package_sha TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('active','archived','quarantined','retired')),
 generation INTEGER NOT NULL CHECK(generation>0), updated_ms INTEGER NOT NULL,
 FOREIGN KEY(skill,version,package_sha) REFERENCES sf3_revisions(skill,version,package_sha)
);
CREATE TABLE sf3_edges(
 skill TEXT NOT NULL, version INTEGER NOT NULL,
 relation TEXT NOT NULL CHECK(relation IN ('requires','complements','conflicts','supersedes','alternative')),
 peer TEXT NOT NULL, peer_version INTEGER NOT NULL, contract_json TEXT NOT NULL CHECK(json_valid(contract_json)),
 CHECK(skill<>peer), PRIMARY KEY(skill,version,relation,peer,peer_version),
 FOREIGN KEY(skill,version) REFERENCES sf3_revisions(skill,version),
 FOREIGN KEY(peer,peer_version) REFERENCES sf3_revisions(skill,version)
);
CREATE INDEX sf3_peer ON sf3_edges(peer,peer_version,relation);
