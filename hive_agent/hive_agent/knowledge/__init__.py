"""Car-code knowledge (Phase A3): typed facts with provenance and a BM25 chunk index of each car's repos.

Car repos are parsed only (Python ast, xml, regex): nothing in a car repo is imported, built or run.
extract.extract_repo -> facts; index.build_index / write_index / load_index -> knowledge/index/<robot_id>.json,
refused when stale against the fleet file; search.search / search_facts -> read-only lookups; cli -> hive-agent.
"""
