"""Step 2: Build and verify the long-context ordinal-binding RL dataset from #162 (2026.12.23-r4).

Builds strictly document-disjoint train (8,000) and held-out eval (600) splits plus a
stratified 400-task teacher solvability sample, then verifies every row with verifyit's
in-process ExactSpec grader across oracle (bare + boxed), copy-last, copy-random,
copy-distractor, empty, and reversed-list baselines.

Design (marin-logbooks#195):
- Haystacks: decontaminated #162 2026.12.23-r4 documents (prose, code, cross-repo) at 8K-128K tokens.
- Regimes: inserted instances + near-miss distractors (~60%) and programmatically mined
  instances from real #162 documents (~40%).
- Task types: count, kth, kth_from_last, relative, ordered_list.
- Ordinals: uniform with early positions oversampled (65% first half); 2-16 instances.
- Placements: spread, clustered, late_heavy (inserted) and natural (mined).
- Formats: document, chat (multi-turn messages), agent_trace.
- Graders: binary exact-match programmatic verifyit ExactSpec; no MRCR templates or nonce prefixes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from verifyit.modes.grade_exact import grade as grade_exact_file
from verifyit.modes.grade_exact import grade_exact_candidate
from verifyit.modes.extract import extract_boxed
from verifyit.spec import EmptyOutputPolicy, ExactSpec

warnings.filterwarnings("ignore", category=SyntaxWarning)

MANIFEST_URL = "s3://marin-us-east-02a/marin/lcemix/mix/2026.12.23-r4/data-262k.json"
DEFAULT_OUT_PREFIX = "s3://marin-us-east-02a/marin/rl-data/lc-ordinality/2026.12.28-v2"
DEFAULT_SEED = 20261229
HARD_MAX_PROMPT_TOKENS = 110_000

# Target length buckets (token ranges: min_tok, target_tok, max_tok) and target mixture shares.
# 128k bucket is capped at <=108k Marin tokens (hard ceiling 110k) so 100% of rows fit cleanly
# inside 131,072-token serving windows across different tokenizers with >=8K generation headroom.
LENGTH_BUCKETS: dict[str, tuple[int, int, int]] = {
    "8k": (5_500, 8_000, 10_500),
    "16k": (11_500, 16_000, 20_500),
    "32k": (23_000, 32_000, 41_000),
    "64k": (46_000, 60_000, 72_000),
    "128k": (74_000, 92_000, 108_000),
}
LENGTH_BUCKET_WEIGHTS: dict[str, float] = {
    "8k": 0.25,
    "16k": 0.25,
    "32k": 0.25,
    "64k": 0.18,
    "128k": 0.07,
}

TASK_TYPES = ("count", "kth", "kth_from_last", "relative", "ordered_list")
TASK_TYPE_WEIGHTS = (0.18, 0.28, 0.18, 0.18, 0.18)

PLACEMENTS = ("spread", "clustered", "late_heavy")
INSTANCE_COUNT_BUCKETS = (
    (2, 2),
    (3, 4),
    (5, 8),
    (9, 12),
    (13, 16),
)
INSTANCE_COUNT_WEIGHTS = (0.16, 0.24, 0.28, 0.18, 0.14)

# Curated #162 r4 component pools (decontaminated caches-r4, English prose + real code + cross-repo).
PROSE_COMPONENTS = (
    "cp_project_gutenberg__32k",
    "cp_project_gutenberg_replay",
    "cp_pre_1929_books__32k",
    "cp_pre_1929_books_replay",
    "cp_caselaw__32k",
    "cp_caselaw_replay",
    "cp_doab__32k",
    "cp_doab_replay",
    "cp_library_of_congress__32k",
    "cp_biodiversity__32k",
    "finepdfs__32k",
    "finepdfs_replay",
    "sec-edgar_replay",
    "institutional_books_replay",
)
CODE_COMPONENTS = (
    "starcoder2_ir_cpp__32k",
    "starcoder2_ir_cpp__64k",
    "starcoder2_ir_rust__32k",
    "starcoder2_ir_rust__64k",
    "starcoder2_documentation__32k",
    "starcoder2_documentation__64k",
    "dolma_code_prose__32k",
    "dolma_code_prose__64k",
    "dolma_code_prose__128k",
    "eai-taxonomy-code-w-dclm__32k",
    "eai-taxonomy-code-w-dclm__64k",
    "swe-rebench-contree__128k",
    "swe-rebench-contree_replay",
)
CROSSREPO_COMPONENTS = (
    "crossrepo_band_topup__32k",
    "crossrepo_prod_v1_topup__32k",
    "crossrepo_band_topup_v5__128k",
)

# ---------------------------------------------------------------------------
# Semantic categories for INSERTED tasks (zero overlap with MRCR templates)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InsertedCategory:
    key: str
    target_label: str
    target_singular: str
    id_prefix: str
    id_label: str
    attr_label: str
    header_tag: str
    distractor_tags: tuple[tuple[str, str], ...]  # (tag_name, description_for_prompt_exclusion)
    attr_pool: tuple[str, ...]
    detail_templates: tuple[str, ...]
    distractor_templates: tuple[str, ...]


INSERTED_CATEGORIES: tuple[InsertedCategory, ...] = (
    InsertedCategory(
        key="sev1_outage",
        target_label="Severity-1 outage alerts",
        target_singular="Severity-1 outage alert",
        id_prefix="INC",
        id_label="incident code",
        attr_label="affected service",
        header_tag="ALERT [SEV-1 OUTAGE]",
        distractor_tags=(
            ("NOTICE [SEV-3 INFO]", "Severity-3 informational notices"),
            ("ADVISORY [MAINTENANCE]", "scheduled maintenance advisories"),
        ),
        attr_pool=(
            "auth-gateway", "billing-ledger", "search-indexer", "metrics-ingestor", "blob-replicator",
            "session-broker", "edge-router", "queue-dispatcher", "catalog-cache", "audit-sink",
            "webhook-relay", "shard-coordinator", "identity-proxy", "event-bus", "schema-registry",
            "checkout-api", "telemetry-collector", "token-minter", "policy-engine", "batch-scheduler",
            "artifact-store", "dns-resolver", "rate-limiter", "notification-hub",
        ),
        detail_templates=(
            "{tag} | Incident: {item_id} | Service: {attr} | Impact: primary write path unavailable for >4m.",
            "{tag} | Incident: {item_id} | Service: {attr} | Impact: error budget exhausted on regional ingress.",
            "{tag} | Incident: {item_id} | Service: {attr} | Impact: quorum lost across active replicas.",
        ),
        distractor_templates=(
            "{dtag} | Ticket: {dist_id} | Service: {attr} | Note: elevated latency observed, self-recovered.",
            "{dtag} | Ticket: {dist_id} | Service: {attr} | Note: rolling restart planned for off-peak window.",
        ),
    ),
    InsertedCategory(
        key="approved_wire",
        target_label="approved wire transfers",
        target_singular="approved wire transfer",
        id_prefix="WIRE",
        id_label="wire reference code",
        attr_label="beneficiary account",
        header_tag="LEDGER [APPROVED WIRE]",
        distractor_tags=(
            ("LEDGER [CANCELLED WIRE]", "cancelled wire records"),
            ("LEDGER [DRAFT INVOICE]", "pending invoice drafts"),
        ),
        attr_pool=(
            "Meridian Logistics", "Northstar Foundry", "Cascade Instruments", "Boreal Freight",
            "Helios Optics", "Redwood Fabrication", "Vanguard Marine", "Summit Biotech",
            "Pacific Avionics", "Solstice Energy", "Alder Packaging", "Cobalt Robotics",
            "Clearwater Rail", "Keystone Precision", "Harborline Metals", "Beacon Genomics",
            "Cinder Glassworks", "Timberline Mining", "Atlas Ceramics", "Crestview Textiles",
        ),
        detail_templates=(
            "{tag} | Ref: {item_id} | Beneficiary: {attr} | Status: settled after dual-signoff.",
            "{tag} | Ref: {item_id} | Beneficiary: {attr} | Status: cleared for same-day settlement.",
        ),
        distractor_templates=(
            "{dtag} | Ref: {dist_id} | Beneficiary: {attr} | Status: voided prior to clearing.",
            "{dtag} | Ref: {dist_id} | Beneficiary: {attr} | Status: awaiting controller review.",
        ),
    ),
    InsertedCategory(
        key="validated_assay",
        target_label="validated assay measurements",
        target_singular="validated assay measurement",
        id_prefix="ASY",
        id_label="assay sample code",
        attr_label="target compound",
        header_tag="LAB RECORD [VALIDATED ASSAY]",
        distractor_tags=(
            ("LAB RECORD [BLANK CALIBRATION]", "calibration blank readings"),
            ("LAB RECORD [FAILED QC]", "failed quality-control runs"),
        ),
        attr_pool=(
            "compound-A14", "alkaloid-K9", "peptide-R22", "ester-M07", "lactam-T41",
            "sterol-C18", "terpene-V05", "amide-B33", "ketone-D12", "phenol-H29",
            "glycoside-N04", "quinone-P16", "indole-S08", "purine-W11", "flavone-E27",
            "coumarin-L19", "alkene-F03", "nitrile-G44", "thiol-J06", "sulfone-Q15",
        ),
        detail_templates=(
            "{tag} | Sample: {item_id} | Compound: {attr} | QC: passed triplicate reproducibility check.",
            "{tag} | Sample: {item_id} | Compound: {attr} | QC: confirmed within nominal standard curve.",
        ),
        distractor_templates=(
            "{dtag} | Sample: {dist_id} | Compound: {attr} | QC: baseline solvent check only.",
            "{dtag} | Sample: {dist_id} | Compound: {attr} | QC: rejected due to baseline drift.",
        ),
    ),
    InsertedCategory(
        key="security_hotfix",
        target_label="security hotfix patches",
        target_singular="security hotfix patch",
        id_prefix="SEC",
        id_label="advisory code",
        attr_label="patched module",
        header_tag="CHANGELOG [SECURITY HOTFIX]",
        distractor_tags=(
            ("CHANGELOG [DEPENDENCY BUMP]", "routine dependency bumps"),
            ("CHANGELOG [DOCS UPDATE]", "documentation-only commits"),
        ),
        attr_pool=(
            "tls-handshake", "jwt-verifier", "xml-parser", "sandbox-runner", "cookie-signer",
            "oauth-callback", "path-normalizer", "tar-extractor", "sql-binder", "ssh-agent",
            "csrf-guard", "header-sanitizer", "cert-loader", "rbac-evaluator", "zip-reader",
            "session-store", "crypto-kdf", "grpc-interceptor", "proxy-acl", "upload-scanner",
        ),
        detail_templates=(
            "{tag} | Advisory: {item_id} | Module: {attr} | Action: patched input boundary check.",
            "{tag} | Advisory: {item_id} | Module: {attr} | Action: revoked unsafe fallback path.",
        ),
        distractor_templates=(
            "{dtag} | Change: {dist_id} | Module: {attr} | Action: refreshed lockfile minor versions.",
            "{dtag} | Change: {dist_id} | Module: {attr} | Action: clarified operator usage notes.",
        ),
    ),
    InsertedCategory(
        key="coldchain_shipment",
        target_label="cold-chain medical shipments",
        target_singular="cold-chain medical shipment",
        id_prefix="CLD",
        id_label="manifest code",
        attr_label="destination depot",
        header_tag="DISPATCH [COLD-CHAIN MEDICAL]",
        distractor_tags=(
            ("DISPATCH [DRY GOODS]", "standard dry-goods shipments"),
            ("DISPATCH [RETURN PARCEL]", "returned parcel logs"),
        ),
        attr_pool=(
            "Anchorage-North", "Zurich-Central", "Halifax-Port", "Denver-West", "Osaka-Bay",
            "Bergen-Fjord", "Belfast-East", "Fukuoka-South", "Calgary-Hub", "Lyon-Metro",
            "Gdansk-Dock", "Porto-Coastal", "Bristol-Gate", "Graz-Valley", "Aarhus-Terminal",
            "Turin-Depot", "Hobart-South", "Valparaiso-Bay", "Reykjavik-Harbor", "Tallinn-Pier",
        ),
        detail_templates=(
            "{tag} | Manifest: {item_id} | Depot: {attr} | Temp: maintained at -20C throughout transit.",
            "{tag} | Manifest: {item_id} | Depot: {attr} | Temp: thermal logger sealed and verified.",
        ),
        distractor_templates=(
            "{dtag} | Manifest: {dist_id} | Depot: {attr} | Note: ambient pallet freight, non-medical.",
            "{dtag} | Manifest: {dist_id} | Depot: {attr} | Note: returned to origin warehouse unopened.",
        ),
    ),
    InsertedCategory(
        key="db_failover",
        target_label="database failover events",
        target_singular="database failover event",
        id_prefix="FOV",
        id_label="failover event code",
        attr_label="database cluster",
        header_tag="OPS EVENT [DB FAILOVER]",
        distractor_tags=(
            ("OPS EVENT [SNAPSHOT]", "routine replica snapshots"),
            ("OPS EVENT [CACHE WARMUP]", "cache warmup notices"),
        ),
        attr_pool=(
            "pg-orders-east", "pg-users-west", "pg-ledger-eu", "pg-catalog-ap", "pg-billing-us",
            "pg-events-central", "pg-metrics-north", "pg-sessions-south", "pg-audit-eu", "pg-inventory-us",
            "pg-shipments-ap", "pg-pricing-west", "pg-search-east", "pg-accounts-eu", "pg-reports-us",
            "pg-tokens-north", "pg-alerts-west", "pg-projects-east", "pg-jobs-central", "pg-assets-ap",
        ),
        detail_templates=(
            "{tag} | Event: {item_id} | Cluster: {attr} | Result: promoted standby replica to primary.",
            "{tag} | Event: {item_id} | Cluster: {attr} | Result: fenced old leader and cut over writes.",
        ),
        distractor_templates=(
            "{dtag} | Event: {dist_id} | Cluster: {attr} | Result: nightly WAL backup uploaded cleanly.",
            "{dtag} | Event: {dist_id} | Cluster: {attr} | Result: preloaded hot index pages on reader.",
        ),
    ),
    InsertedCategory(
        key="arbitration_award",
        target_label="binding arbitration awards",
        target_singular="binding arbitration award",
        id_prefix="ARB",
        id_label="docket code",
        attr_label="disputed contract",
        header_tag="FILING [BINDING ARBITRATION AWARD]",
        distractor_tags=(
            ("FILING [CONTINUANCE]", "procedural continuance orders"),
            ("FILING [RECEIPT]", "administrative filing receipts"),
        ),
        attr_pool=(
            "Port-Lease-19", "Grid-Supply-42", "Timber-Rights-08", "Rail-Access-31", "Water-Compact-14",
            "Spectrum-Lot-55", "Bridge-Toll-27", "Harbor-Dredge-06", "Pipeline-Row-63", "Freight-Pool-21",
            "Quarry-Grant-11", "Canal-Lock-38", "Solar-Offtake-49", "Wind-Easement-17", "Transit-Concession-04",
            "Fiber-Trunk-72", "Terminal-Berth-29", "Storage-Vault-15", "Dam-Release-88", "Substation-Link-33",
        ),
        detail_templates=(
            "{tag} | Docket: {item_id} | Contract: {attr} | Disposition: final binding award entered.",
            "{tag} | Docket: {item_id} | Contract: {attr} | Disposition: panel issued enforceable ruling.",
        ),
        distractor_templates=(
            "{dtag} | Docket: {dist_id} | Contract: {attr} | Disposition: hearing date extended by 30 days.",
            "{dtag} | Docket: {dist_id} | Contract: {attr} | Disposition: clerk acknowledged exhibit bundle.",
        ),
    ),
    InsertedCategory(
        key="memory_leak_bug",
        target_label="memory-leak bug reports",
        target_singular="memory-leak bug report",
        id_prefix="MEM",
        id_label="bug ticket code",
        attr_label="subsystem",
        header_tag="TRIAGE [MEMORY-LEAK BUG]",
        distractor_tags=(
            ("TRIAGE [UI TWEAK]", "UI layout tweaks"),
            ("TRIAGE [FEATURE REQUEST]", "feature requests"),
        ),
        attr_pool=(
            "decoder-pool", "ring-buffer", "ast-cache", "worker-reaper", "socket-mux",
            "arena-allocator", "frame-encoder", "index-merger", "stream-parser", "batch-packer",
            "tensor-staging", "prefetch-queue", "mmap-reader", "log-rotator", "metrics-ring",
            "chunk-compactor", "http-pool", "codec-context", "query-planner", "trace-collector",
        ),
        detail_templates=(
            "{tag} | Ticket: {item_id} | Subsystem: {attr} | Symptom: RSS grows monotonically under steady load.",
            "{tag} | Ticket: {item_id} | Subsystem: {attr} | Symptom: unreleased buffers persist after teardown.",
        ),
        distractor_templates=(
            "{dtag} | Ticket: {dist_id} | Subsystem: {attr} | Note: adjust column padding on narrow viewports.",
            "{dtag} | Ticket: {dist_id} | Subsystem: {attr} | Note: proposal to add export shortcut button.",
        ),
    ),
    InsertedCategory(
        key="converged_ablation",
        target_label="converged ablation runs",
        target_singular="converged ablation run",
        id_prefix="ABL",
        id_label="run code",
        attr_label="tested variant",
        header_tag="EXPERIMENT [CONVERGED ABLATION]",
        distractor_tags=(
            ("EXPERIMENT [DIVERGED RUN]", "diverged runs"),
            ("EXPERIMENT [DRY-RUN SMOKE]", "dry-run smoke checks"),
        ),
        attr_pool=(
            "rope-base-5m", "swa-window-4k", "norm-eps-1e6", "qk-norm-fp32", "clip-ratio-015",
            "lr-cosine-3e6", "warmup-250", "router-aux-002", "kv-heads-8", "gelu-approx",
            "grad-clip-05", "batch-pack-v2", "sink-tokens-4", "bias-decay-0", "ema-alpha-995",
            "weight-tie-off", "chunk-proj-512", "fp8-delayed", "alibi-slope-v1", "zloss-1e4",
        ),
        detail_templates=(
            "{tag} | Run: {item_id} | Variant: {attr} | Outcome: converged cleanly over full schedule.",
            "{tag} | Run: {item_id} | Variant: {attr} | Outcome: final validation loss stabilized.",
        ),
        distractor_templates=(
            "{dtag} | Run: {dist_id} | Variant: {attr} | Outcome: aborted after loss spike to NaN.",
            "{dtag} | Run: {dist_id} | Variant: {attr} | Outcome: 2-step wiring check only, no training.",
        ),
    ),
    InsertedCategory(
        key="confirmed_sighting",
        target_label="confirmed wildlife sightings",
        target_singular="confirmed wildlife sighting",
        id_prefix="OBS",
        id_label="observation code",
        attr_label="monitoring sector",
        header_tag="FIELD LOG [CONFIRMED SIGHTING]",
        distractor_tags=(
            ("FIELD LOG [UNVERIFIED REPORT]", "unverified reports"),
            ("FIELD LOG [WEATHER READING]", "weather station readings"),
        ),
        attr_pool=(
            "Cedar-Ridge", "Granite-Basin", "Willow-Marsh", "Alder-Creek", "Pine-Saddle",
            "Spruce-Hollow", "Juniper-Mesa", "Basalt-Point", "Birch-Flats", "Meadow-Pass",
            "Hemlock-Gorge", "Aspen-Bench", "Tundra-Rim", "Lichen-Crag", "Tamarack-Bog",
            "Cypress-Bend", "Redrock-Canyon", "Moss-Terrace", "Shale-Bluff", "Foothill-Draw",
        ),
        detail_templates=(
            "{tag} | Observation: {item_id} | Sector: {attr} | Evidence: camera-trap photo verified by biologist.",
            "{tag} | Observation: {item_id} | Sector: {attr} | Evidence: visual tag confirmed with telemetry ping.",
        ),
        distractor_templates=(
            "{dtag} | Entry: {dist_id} | Sector: {attr} | Note: secondhand hiker note without photograph.",
            "{dtag} | Entry: {dist_id} | Sector: {attr} | Note: barometric pressure 1014 hPa, wind NW 8 kt.",
        ),
    ),
)

# ---------------------------------------------------------------------------
# Agent-trace tool definitions (for agent_trace format)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AgentToolSpec:
    key: str
    target_tool: str
    distractor_tools: tuple[str, ...]
    id_prefix: str
    result_field: str
    attr_field: str
    attr_pool: tuple[str, ...]
    target_cmd_template: str
    distractor_cmd_template: str


AGENT_TOOL_SPECS: tuple[AgentToolSpec, ...] = (
    AgentToolSpec(
        key="agent_grep",
        target_tool="grep",
        distractor_tools=("rg", "find"),
        id_prefix="MATCH",
        result_field="matched token",
        attr_field="searched file",
        attr_pool=(
            "config_loader.py", "session_store.py", "token_router.py", "batch_queue.py", "cache_index.py",
            "worker_pool.py", "retry_policy.py", "schema_check.py", "event_sink.py", "metric_flush.py",
            "auth_guard.py", "shard_map.py", "stream_io.py", "clock_sync.py", "health_probe.py",
            "state_ledger.py", "job_packer.py", "checkpoint_io.py", "wire_codec.py", "task_runner.py",
        ),
        target_cmd_template="grep -n '{pattern}' src/{attr}",
        distractor_cmd_template="{dtool} '{pattern}' src/{attr}",
    ),
    AgentToolSpec(
        key="agent_pytest",
        target_tool="pytest",
        distractor_tools=("mypy", "ruff"),
        id_prefix="CASE",
        result_field="failing test ID",
        attr_field="test module",
        attr_pool=(
            "tests/test_router.py", "tests/test_cache.py", "tests/test_codec.py", "tests/test_ledger.py",
            "tests/test_queue.py", "tests/test_auth.py", "tests/test_packer.py", "tests/test_worker.py",
            "tests/test_schema.py", "tests/test_retry.py", "tests/test_metrics.py", "tests/test_shards.py",
            "tests/test_stream.py", "tests/test_clock.py", "tests/test_probe.py", "tests/test_runner.py",
            "tests/test_store.py", "tests/test_guard.py", "tests/test_index.py", "tests/test_sink.py",
        ),
        target_cmd_template="pytest -q {attr}",
        distractor_cmd_template="{dtool} check {attr}",
    ),
    AgentToolSpec(
        key="agent_sql",
        target_tool="sql_query",
        distractor_tools=("redis_get", "kv_stat"),
        id_prefix="ROW",
        result_field="returned record key",
        attr_field="queried table",
        attr_pool=(
            "orders_v2", "invoices_raw", "sessions_active", "audits_daily", "jobs_history",
            "workers_live", "shards_meta", "events_staged", "users_org", "tokens_issued",
            "deployments_prod", "alerts_open", "metrics_hourly", "artifacts_pin", "batches_done",
            "queues_depth", "replicas_lag", "policies_v3", "grants_acl", "commits_idx",
        ),
        target_cmd_template="sql_query \"SELECT key FROM {attr} WHERE status='pending' LIMIT 1\"",
        distractor_cmd_template="{dtool} \"lookup:{attr}:latest\"",
    ),
    AgentToolSpec(
        key="agent_http",
        target_tool="http_get",
        distractor_tools=("dns_lookup", "tcp_ping"),
        id_prefix="REQ",
        result_field="response trace ID",
        attr_field="endpoint path",
        attr_pool=(
            "/v1/health", "/v1/metrics", "/v1/workers", "/v1/shards", "/v1/ledger",
            "/v1/queue", "/v1/leases", "/v1/tokens", "/v1/events", "/v1/status",
            "/v2/jobs", "/v2/batches", "/v2/checkpoints", "/v2/artifacts", "/v2/configs",
            "/v2/policies", "/v2/routes", "/v2/nodes", "/v2/peers", "/v2/summary",
        ),
        target_cmd_template="http_get https://internal.svc{attr}",
        distractor_cmd_template="{dtool} internal.svc{attr}",
    ),
)

# ---------------------------------------------------------------------------
# Closed, unambiguous proper-noun sets for MINED natural prose tasks
# ---------------------------------------------------------------------------

# Unambiguous US states (excluding Washington, New York, Georgia to avoid city/person/country ambiguity).
UNAMBIGUOUS_US_STATES: tuple[str, ...] = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa", "Kansas",
    "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota",
    "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey",
    "New Mexico", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania",
    "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont",
    "Virginia", "West Virginia", "Wisconsin", "Wyoming",
)
# Reject slices containing ambiguous states, hyphenated forms, demonyms, or state-named cities/rivers.
AMBIGUOUS_STATE_REGEX = re.compile(
    r"(?i)(?:new[-\s]+york|washington|georgia|district\s+of\s+columbia|new\s+england|"
    r"(?:new|north|south|west|rhode)-(?:jersey|mexico|hampshire|carolina|dakota|virginia|island)|"
    r"californian|texan|virginian|alaskan|floridian|pennsylvanian|jerseys|missourian|kentuckian|"
    r"ohioan|indianan|oregonian|minnesotan|coloradan|nevadan|utahn|hawaiian|iowan|kansan|"
    r"louisianan|marylander|michigander|montanan|nebraskan|oklahoman|tennessean|vermonter|"
    r"wisconsinite|wyomingite|alabamian|arizonan|arkansan|delawarean|idahoan|illinoisan|carolinian|dakotan)"
)
STATE_PLACE_QUALIFIER_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in UNAMBIGUOUS_US_STATES) + r")\s+(?:River|City|County|Creek|Valley|Bay)\b",
    re.IGNORECASE,
)

MONTH_NAMES_GROUP = r"January|February|March|April|May|June|July|August|September|October|November|December"
# Match any 4-digit year with no hidden year-range filter.
MONTH_YEAR_RE = re.compile(rf"\b({MONTH_NAMES_GROUP})\s+(\d{{4}})\b")
# Reject borderline date formats so <Month> <YYYY> is 100% unambiguous.
AMBIG_MONTH_DATE_RE = re.compile(
    rf"(?i)(?:\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH_NAMES_GROUP})\s+\d{{4}}\b|"
    rf"\b(?:{MONTH_NAMES_GROUP}),\s+\d{{4}}\b|"
    rf"\b(?:{MONTH_NAMES_GROUP})\s+of\s+\d{{4}}\b|"
    rf"\b(?:{MONTH_NAMES_GROUP})\s+\d{{4}}\s*[-–]\s*\d{{2,4}}\b)"
)
DAY_DATE_DISTRACTOR_RE = re.compile(rf"\b(?:{MONTH_NAMES_GROUP})\s+\d{{1,2}}\b", re.IGNORECASE)

# Crisp ISO-8601 dates (YYYY-MM-DD) with valid calendar month/day.
ISO_DATE_RE = re.compile(r"(?<![0-9-])(\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01]))(?![0-9-])")
AMBIG_ISO_LIKE_RE = re.compile(r"(?<![0-9-])\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}")

# ---------------------------------------------------------------------------
# Helpers: ordinal formatting, weighted early-oversampled ordinal selection
# ---------------------------------------------------------------------------

def ordinal_word(n: int) -> str:
    if 11 <= (n % 100) <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def sample_instance_count(rng: random.Random) -> int:
    lo, hi = rng.choices(INSTANCE_COUNT_BUCKETS, weights=INSTANCE_COUNT_WEIGHTS, k=1)[0]
    return rng.randint(lo, hi)


def sample_ordinal_early_oversampled(rng: random.Random, n: int, *, exclude_last: bool = False) -> int:
    """Sample 1-indexed ordinal uniformly with early positions oversampled (~65% first half).

    When ``exclude_last=True``, never picks ``n`` (useful when n>=2 and we want extra
    anti-recency pressure, while still keeping ``n`` represented in general).
    """
    candidates = list(range(1, n if exclude_last and n > 1 else n + 1))
    half = max(1, math.ceil(n / 2))
    weights = []
    for pos in candidates:
        if pos <= half:
            # First half gets ~65% total mass; 1st and 2nd get an extra slight boost.
            w = 0.65 / half
            if pos == 1:
                w *= 1.25
        else:
            tail = max(1, len(candidates) - half)
            w = 0.35 / tail
            if pos == n:
                # De-emphasize the very last position so recency shortcut scores poorly.
                w *= 0.45
        weights.append(w)
    return rng.choices(candidates, weights=weights, k=1)[0]


def sample_kth_from_last(rng: random.Random, n: int) -> int:
    """Sample m-th from last (1-indexed from end: m=1 is last, m=n is first).

    Oversamples larger m (earlier positions in the document) so the recency shortcut fails.
    """
    if n == 2:
        # 80% 2nd-from-last (= 1st), 20% 1st-from-last (= last)
        return 2 if rng.random() < 0.80 else 1
    candidates = list(range(1, n + 1))
    # Map m-from-last -> forward position pos = n - m + 1; weight by early forward position.
    weights = []
    half = max(1, math.ceil(n / 2))
    for m in candidates:
        pos = n - m + 1
        if m == 1:
            w = 0.08 / n  # very rare to ask for "1st from last"
        elif pos <= half:
            w = 0.65 / half
        else:
            w = 0.35 / max(1, n - half)
        weights.append(w)
    return rng.choices(candidates, weights=weights, k=1)[0]


def compute_insertion_indices(
    rng: random.Random,
    num_slots: int,
    num_targets: int,
    num_distractors: int,
    placement: str,
) -> tuple[list[int], list[int]]:
    """Choose slot indices strictly within [1, num_slots-2] for targets and distractors.

    Never expands num_slots beyond the caller's actual slot count (fixes silent slot-drop bug).
    Returns ([], []) if num_slots cannot fit num_targets cleanly.
    """
    usable = list(range(1, max(1, num_slots - 1)))
    if len(usable) < num_targets:
        return [], []

    if placement == "spread":
        # Evenly spread targets across [5%, 95%] with small jitter.
        target_slots = []
        span = len(usable)
        for i in range(num_targets):
            frac = (i + 0.5) / num_targets
            center = int(frac * span)
            jitter = max(1, span // (num_targets * 3))
            lo = max(0, center - jitter)
            hi = min(span - 1, center + jitter)
            pick = rng.randint(lo, hi)
            target_slots.append(usable[pick])
        target_slots = sorted(set(target_slots))
        while len(target_slots) < num_targets:
            cand = rng.choice(usable)
            if cand not in target_slots:
                target_slots.append(cand)
        target_slots.sort()
    elif placement == "clustered":
        # Pack all targets into a 20-30% window placed early, middle, or late.
        band = rng.choice(("early", "middle", "late"))
        span = len(usable)
        win_len = max(num_targets + 2, int(span * rng.uniform(0.18, 0.28)))
        if band == "early":
            start = int(span * 0.08)
        elif band == "middle":
            start = int(span * 0.36)
        else:
            start = max(0, int(span * 0.68) - win_len // 3)
        end = min(span, start + win_len)
        window = usable[start:end]
        if len(window) < num_targets:
            window = usable[: max(num_targets, len(window))]
        target_slots = sorted(rng.sample(window, num_targets))
    elif placement == "late_heavy":
        # Place 1-2 early targets in the first 30% and pack the remaining 65-80% into the last 35%.
        span = len(usable)
        early_count = 1 if num_targets <= 3 else min(max(1, num_targets // 4), 3)
        late_count = num_targets - early_count
        early_pool = usable[: max(early_count + 2, int(span * 0.30))]
        late_pool = usable[min(span - late_count - 1, int(span * 0.65)) :]
        if len(late_pool) < late_count:
            late_pool = usable[-late_count:]
        early_slots = rng.sample(early_pool, min(early_count, len(early_pool)))
        rem_late = [s for s in late_pool if s not in early_slots]
        late_slots = rng.sample(rem_late, min(late_count, len(rem_late)))
        target_slots = sorted(early_slots + late_slots)
        while len(target_slots) < num_targets:
            cand = rng.choice(usable)
            if cand not in target_slots:
                target_slots.append(cand)
        target_slots.sort()
    else:
        raise ValueError(f"Unknown placement: {placement}")

    free = [s for s in usable if s not in target_slots]
    d_count = min(num_distractors, len(free))
    distractor_slots = sorted(rng.sample(free, d_count)) if d_count > 0 else []
    return target_slots, distractor_slots


def make_unique_ids(rng: random.Random, prefix: str, count: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    while len(out) < count:
        code = f"{prefix}-{rng.randint(1000, 9999)}{rng.choice(letters)}"
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


# ---------------------------------------------------------------------------
# Question & contract builder (shared across inserted & mined tasks)
# ---------------------------------------------------------------------------

def build_ordinal_question(
    rng: random.Random,
    *,
    task_type: str,
    target_plural: str,
    target_singular: str,
    answer_noun: str,
    answers: list[str],
    anchors: list[str] | None,
    anchor_phrase_fn: Any | None,
    exclusion_note: str = "",
    ignore_case: bool = False,
) -> dict[str, Any]:
    """Construct the question text, expected answer list, and metadata for one ordinal task."""
    n = len(answers)
    assert n >= 2, "Need at least 2 instances"
    assert len(set(a.casefold() if ignore_case else a for a in answers)) == n, "Instance answers must be pairwise distinct"

    excl = f" {exclusion_note}" if exclusion_note else ""
    plain_note = " Write plain text inside \\boxed{...} with no LaTeX commands or escapes (do not use \\text{...}, \\_, or \\ )."

    if task_type == "count":
        question = (
            f"How many {target_plural} appear in the context above?{excl} "
            f"Respond with the exact integer inside \\boxed{{...}}.{plain_note}"
        )
        return {
            "question": question,
            "expected": [str(n)],
            "gold_answer": str(n),
            "target_ordinal": None,
            "target_position_frac": None,
            "ignore_case": True,
        }

    if task_type == "kth":
        k = sample_ordinal_early_oversampled(rng, n)
        gold = answers[k - 1]
        question = (
            f"What is the {answer_noun} of the {ordinal_word(k)} (1-indexed) {target_singular} "
            f"in order of appearance?{excl} "
            f"Respond with only the exact {answer_noun} inside \\boxed{{...}}.{plain_note}"
        )
        return {
            "question": question,
            "expected": [gold],
            "gold_answer": gold,
            "target_ordinal": k,
            "target_position_frac": round(k / n, 4),
            "ignore_case": ignore_case,
        }

    if task_type == "kth_from_last":
        m = sample_kth_from_last(rng, n)
        fwd_pos = n - m + 1
        gold = answers[fwd_pos - 1]
        if m == 1:
            desc = f"last {target_singular}"
        elif m == 2:
            desc = f"second-to-last (2nd from last) {target_singular}"
        else:
            desc = f"{ordinal_word(m)}-from-last {target_singular} (where 1st from last is the final one)"
        question = (
            f"What is the {answer_noun} of the {desc}?{excl} "
            f"Respond with only the exact {answer_noun} inside \\boxed{{...}}.{plain_note}"
        )
        return {
            "question": question,
            "expected": [gold],
            "gold_answer": gold,
            "target_ordinal": fwd_pos,
            "target_position_frac": round(fwd_pos / n, 4),
            "ignore_case": ignore_case,
        }

    if task_type == "relative":
        # Anchor on an instance and ask for immediately before (-1) or immediately after (+1),
        # preferring non-final target positions so recency shortcut fails.
        possible: list[tuple[int, int]] = []  # (anchor_idx, delta) -> target_idx = anchor_idx + delta
        for idx in range(n):
            if idx - 1 >= 0:
                possible.append((idx, -1))
            if idx + 1 < n:
                possible.append((idx, +1))
        # Weight pairs whose target is in the first half higher, and de-weight target == n-1.
        half = max(1, math.ceil(n / 2))
        weights = []
        for anchor_idx, delta in possible:
            t_pos = anchor_idx + delta + 1
            if t_pos == n:
                weights.append(0.15)
            elif t_pos <= half:
                weights.append(2.2)
            else:
                weights.append(1.0)
        anchor_idx, delta = rng.choices(possible, weights=weights, k=1)[0]
        target_idx = anchor_idx + delta
        gold = answers[target_idx]
        direction = "immediately before" if delta == -1 else "immediately after"
        if anchors is not None and anchor_phrase_fn is not None:
            anchor_desc = anchor_phrase_fn(anchors[anchor_idx])
        else:
            anchor_desc = f"the {target_singular} with {answer_noun} `{answers[anchor_idx]}`"
        question = (
            f"Considering only {target_plural} in order of appearance, what is the {answer_noun} of the "
            f"{target_singular} {direction} {anchor_desc}?{excl} "
            f"Respond with only the exact {answer_noun} inside \\boxed{{...}}.{plain_note}"
        )
        return {
            "question": question,
            "expected": [gold],
            "gold_answer": gold,
            "target_ordinal": target_idx + 1,
            "target_position_frac": round((target_idx + 1) / n, 4),
            "ignore_case": ignore_case,
        }

    if task_type == "ordered_list":
        # If N <= 6, ask for ALL in order; if N > 6, ask for either the first m (m in 3..5) or positions 1..m
        # (keeping early positions emphasized and outputs concise).
        if n <= 6:
            sub = list(answers)
            scope = f"all {target_plural}"
        else:
            m = rng.randint(3, min(5, n - 1))
            sub = list(answers[:m])
            scope = f"the first {m} {target_plural}"
        # Guard: no commas or newlines inside individual list items for verifyit ExactSpec splitting.
        assert all("," not in item and "\n" not in item for item in sub)
        gold_str = ", ".join(sub)
        question = (
            f"List the {answer_noun}s of {scope} in their exact order of appearance, "
            f"separated by commas inside \\boxed{{...}}.{excl}{plain_note}"
        )
        return {
            "question": question,
            "expected": sub,
            "gold_answer": gold_str,
            "target_ordinal": None,
            "target_position_frac": None,
            "ignore_case": ignore_case,
        }

    raise ValueError(f"Unknown task_type: {task_type}")


# ---------------------------------------------------------------------------
# Clean text slicing utilities for #162 documents
# ---------------------------------------------------------------------------

def is_clean_english_text(text: str) -> bool:
    if len(text) < 2000:
        return False
    sample = text[:8000]
    ascii_chars = sum(1 for c in sample if 32 <= ord(c) <= 126 or c in "\n\r\t")
    if ascii_chars / len(sample) < 0.94:
        return False
    letters = sum(1 for c in sample if c.isalpha())
    if letters / len(sample) < 0.55:
        return False
    return True


def split_clean_paragraphs(text: str, min_chars: int = 120, max_chars: int = 2400) -> list[str]:
    raw_parts = re.split(r"\n\s*\n", text)
    out: list[str] = []
    for part in raw_parts:
        collapsed = re.sub(r"\s+", " ", part).strip()
        if min_chars <= len(collapsed) <= max_chars:
            out.append(collapsed)
    return out


def split_code_blocks(text: str, target_block_chars: int = 1200) -> list[str]:
    lines = text.splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    buf_chars = 0
    for line in lines:
        buf.append(line)
        buf_chars += len(line) + 1
        if buf_chars >= target_block_chars and (line.strip() == "" or line.startswith(("def ", "class ", "fn ", "pub ", "void ", "int ", "File: "))):
            blocks.append("\n".join(buf).strip())
            buf, buf_chars = [], 0
    if buf:
        rem = "\n".join(buf).strip()
        if rem:
            blocks.append(rem)
    return blocks


def slice_segments_to_tokens(
    segments: list[str],
    target_tokens: int,
    rng: random.Random,
    chars_per_tok: float = 3.8,
) -> list[str]:
    """Take a contiguous slice of natural segments roughly matching target_tokens."""
    if not segments:
        return []
    target_chars = int(target_tokens * chars_per_tok)
    total_chars = sum(len(s) for s in segments)
    if total_chars <= target_chars:
        return list(segments)
    # Pick a random starting segment that leaves enough remaining text.
    cum = [0]
    for s in segments:
        cum.append(cum[-1] + len(s) + 2)
    max_start = 0
    for i in range(len(segments)):
        if cum[-1] - cum[i] >= int(target_chars * 0.85):
            max_start = i
        else:
            break
    start = rng.randint(0, max_start) if max_start > 0 else 0
    chosen: list[str] = []
    acc = 0
    for s in segments[start:]:
        chosen.append(s)
        acc += len(s) + 2
        if acc >= target_chars:
            break
    return chosen


# ---------------------------------------------------------------------------
# Generators: INSERTED (document, chat, agent_trace)
# ---------------------------------------------------------------------------

def generate_inserted_document_task(
    rng: random.Random,
    *,
    haystack_segments: list[str],
    domain: str,
    task_type: str,
    placement: str,
    num_instances: int,
) -> dict[str, Any] | None:
    cat = rng.choice(INSERTED_CATEGORIES)
    if len(haystack_segments) < num_instances + 4:
        return None
    # Guard against accidental collisions with category header tags in raw haystack.
    joined_raw = "\n".join(haystack_segments)
    if cat.header_tag in joined_raw or any(dtag in joined_raw for dtag, _ in cat.distractor_tags):
        return None

    num_distractors = rng.randint(max(2, num_instances // 2), min(12, num_instances + 4))
    attrs = rng.sample(cat.attr_pool, k=min(len(cat.attr_pool), num_instances + num_distractors))
    if len(attrs) < num_instances + 1:
        return None
    target_attrs = attrs[:num_instances]
    dist_attrs = [attrs[(num_instances + i) % len(attrs)] for i in range(num_distractors)]

    target_ids = make_unique_ids(rng, cat.id_prefix, num_instances)
    dist_ids = make_unique_ids(rng, "REF", num_distractors)

    target_slots, dist_slots = compute_insertion_indices(
        rng, len(haystack_segments), num_instances, num_distractors, placement
    )
    if len(target_slots) != num_instances:
        return None

    insertions: dict[int, list[str]] = defaultdict(list)
    for idx, slot in enumerate(target_slots):
        tpl = rng.choice(cat.detail_templates)
        line = tpl.format(tag=cat.header_tag, item_id=target_ids[idx], attr=target_attrs[idx])
        insertions[slot].append(line)
    for idx, slot in enumerate(dist_slots):
        dtag, _ = rng.choice(cat.distractor_tags)
        tpl = rng.choice(cat.distractor_templates)
        line = tpl.format(dtag=dtag, dist_id=dist_ids[idx], attr=dist_attrs[idx])
        insertions[slot].append(line)

    out_parts: list[str] = []
    for i, seg in enumerate(haystack_segments):
        if i in insertions:
            for item in insertions[i]:
                out_parts.append(item)
        out_parts.append(seg)

    doc_text = "\n\n".join(out_parts)
    dist_desc = " and ".join(desc for _, desc in cat.distractor_tags)
    excl = f"Ignore {dist_desc}."
    q = build_ordinal_question(
        rng,
        task_type=task_type,
        target_plural=cat.target_label,
        target_singular=cat.target_singular,
        answer_noun=cat.id_label,
        answers=target_ids,
        anchors=target_attrs,
        anchor_phrase_fn=lambda a: f"the {cat.target_singular} for {cat.attr_label} `{a}`",
        exclusion_note=excl,
        ignore_case=False,
    )
    prompt = (
        f"Read the following long {domain} document carefully. Embedded throughout it are structured "
        f"records of several types, including {cat.target_label} (marked `{cat.header_tag}`).\n\n"
        f"<document>\n{doc_text}\n</document>\n\n"
        f"{q['question']}"
    )
    return {
        "regime": "inserted",
        "format": "document",
        "domain": domain,
        "category": cat.key,
        "placement": placement,
        "task_type": task_type,
        "num_instances": num_instances,
        "num_distractors": len(dist_slots),
        "messages": [{"role": "user", "content": prompt}],
        "expected": q["expected"],
        "gold_answer": q["gold_answer"],
        "ignore_case": q["ignore_case"],
        "target_ordinal": q["target_ordinal"],
        "target_position_frac": q["target_position_frac"],
        "all_instance_answers": target_ids,
        "distractor_answers": dist_ids[: len(dist_slots)],
    }


def generate_inserted_chat_task(
    rng: random.Random,
    *,
    haystack_segments: list[str],
    domain: str,
    task_type: str,
    placement: str,
    num_instances: int,
) -> dict[str, Any] | None:
    """Build a multi-turn technical review chat (NO MRCR writing requests or nonces)."""
    cat = rng.choice(INSERTED_CATEGORIES)
    # Group haystack segments into 14-30 filler turns.
    num_turns = max(num_instances + 8, min(30, max(14, len(haystack_segments) // 2)))
    chunks: list[str] = []
    if len(haystack_segments) < num_turns:
        return None
    step = len(haystack_segments) / num_turns
    for i in range(num_turns):
        lo = int(i * step)
        hi = int((i + 1) * step)
        chunks.append("\n\n".join(haystack_segments[lo:hi]))

    joined_raw = "\n".join(chunks)
    if cat.header_tag in joined_raw or any(dtag in joined_raw for dtag, _ in cat.distractor_tags):
        return None

    num_distractors = rng.randint(max(2, num_instances // 2), min(10, num_instances + 3))
    attrs = rng.sample(cat.attr_pool, k=min(len(cat.attr_pool), num_instances + num_distractors))
    if len(attrs) < num_instances + 1:
        return None
    target_attrs = attrs[:num_instances]
    dist_attrs = [attrs[(num_instances + i) % len(attrs)] for i in range(num_distractors)]
    target_ids = make_unique_ids(rng, cat.id_prefix, num_instances)
    dist_ids = make_unique_ids(rng, "REF", num_distractors)

    total_slots = num_turns + num_instances + num_distractors
    target_slots, dist_slots = compute_insertion_indices(
        rng, total_slots, num_instances, num_distractors, placement
    )
    if len(target_slots) != num_instances:
        return None

    target_slot_map = {slot: idx for idx, slot in enumerate(target_slots)}
    dist_slot_map = {slot: idx for idx, slot in enumerate(dist_slots)}

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are an operations and document-review assistant. The user will share excerpts "
                "from a long corpus along with structured status entries during the session. Track "
                "entries accurately in chronological order."
            ),
        }
    ]
    filler_idx = 0
    ack_templates = (
        "Noted excerpt {k} ({words} words). Ready for the next item.",
        "Logged section {k} ({words} words). Send the next update when ready.",
        "Recorded corpus block {k} ({words} words). Continuing review.",
    )
    for slot in range(total_slots):
        if slot in target_slot_map:
            idx = target_slot_map[slot]
            tpl = rng.choice(cat.detail_templates)
            entry = tpl.format(tag=cat.header_tag, item_id=target_ids[idx], attr=target_attrs[idx])
            messages.append({"role": "user", "content": f"Log this incoming record:\n{entry}"})
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Recorded {cat.target_singular} `{target_ids[idx]}` for {cat.attr_label} `{target_attrs[idx]}`.",
                }
            )
        elif slot in dist_slot_map:
            idx = dist_slot_map[slot]
            dtag, ddesc = rng.choice(cat.distractor_tags)
            tpl = rng.choice(cat.distractor_templates)
            entry = tpl.format(dtag=dtag, dist_id=dist_ids[idx], attr=dist_attrs[idx])
            messages.append({"role": "user", "content": f"Log this incoming record:\n{entry}"})
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Recorded non-target entry `{dist_ids[idx]}` ({dtag}) for `{dist_attrs[idx]}`.",
                }
            )
        elif filler_idx < len(chunks):
            chunk = chunks[filler_idx]
            filler_idx += 1
            messages.append(
                {
                    "role": "user",
                    "content": f"Background {domain} excerpt #{filler_idx} for context:\n\n{chunk}",
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": rng.choice(ack_templates).format(k=filler_idx, words=len(chunk.split())),
                }
            )

    dist_desc = " and ".join(desc for _, desc in cat.distractor_tags)
    excl = f"Ignore {dist_desc} and background excerpts."
    q = build_ordinal_question(
        rng,
        task_type=task_type,
        target_plural=cat.target_label,
        target_singular=cat.target_singular,
        answer_noun=cat.id_label,
        answers=target_ids,
        anchors=target_attrs,
        anchor_phrase_fn=lambda a: f"the {cat.target_singular} for {cat.attr_label} `{a}`",
        exclusion_note=excl,
        ignore_case=False,
    )
    messages.append({"role": "user", "content": q["question"]})
    return {
        "regime": "inserted",
        "format": "chat",
        "domain": domain,
        "category": cat.key,
        "placement": placement,
        "task_type": task_type,
        "num_instances": num_instances,
        "num_distractors": len(dist_slots),
        "messages": messages,
        "expected": q["expected"],
        "gold_answer": q["gold_answer"],
        "ignore_case": q["ignore_case"],
        "target_ordinal": q["target_ordinal"],
        "target_position_frac": q["target_position_frac"],
        "all_instance_answers": target_ids,
        "distractor_answers": dist_ids[: len(dist_slots)],
    }


def generate_inserted_agent_trace_task(
    rng: random.Random,
    *,
    haystack_segments: list[str],
    domain: str,
    task_type: str,
    placement: str,
    num_instances: int,
) -> dict[str, Any] | None:
    """Build a realistic multi-step coding/ops agent execution trace over #162 file chunks."""
    spec = rng.choice(AGENT_TOOL_SPECS)
    num_reads = max(num_instances + 6, min(24, max(10, len(haystack_segments) // 2)))
    if len(haystack_segments) < num_reads:
        return None
    chunks: list[str] = []
    step = len(haystack_segments) / num_reads
    for i in range(num_reads):
        lo = int(i * step)
        hi = int((i + 1) * step)
        chunks.append("\n\n".join(haystack_segments[lo:hi]))

    num_distractors = rng.randint(max(2, num_instances // 2), min(10, num_instances + 3))
    attrs = rng.sample(spec.attr_pool, k=min(len(spec.attr_pool), num_instances + num_distractors))
    if len(attrs) < num_instances + 1:
        return None
    target_attrs = attrs[:num_instances]
    dist_attrs = [attrs[(num_instances + i) % len(attrs)] for i in range(num_distractors)]
    target_ids = make_unique_ids(rng, spec.id_prefix, num_instances)
    dist_ids = make_unique_ids(rng, "ALT", num_distractors)

    total_steps = num_reads + num_instances + num_distractors
    target_slots, dist_slots = compute_insertion_indices(
        rng, total_steps, num_instances, num_distractors, placement
    )
    if len(target_slots) != num_instances:
        return None

    target_slot_map = {slot: idx for idx, slot in enumerate(target_slots)}
    dist_slot_map = {slot: idx for idx, slot in enumerate(dist_slots)}

    trace_blocks: list[str] = []
    read_idx = 0
    step_num = 0
    for slot in range(total_steps):
        if slot in target_slot_map:
            idx = target_slot_map[slot]
            step_num += 1
            cmd = spec.target_cmd_template.format(pattern=f"sym_{idx+1}", attr=target_attrs[idx])
            trace_blocks.append(
                f"[Step {step_num}] TOOL_CALL name={spec.target_tool}\n"
                f"command: {cmd}\n"
                f"stdout: {spec.result_field}={target_ids[idx]} | {spec.attr_field}={target_attrs[idx]} | status=ok"
            )
        elif slot in dist_slot_map:
            idx = dist_slot_map[slot]
            step_num += 1
            dtool = rng.choice(spec.distractor_tools)
            cmd = spec.distractor_cmd_template.format(dtool=dtool, pattern=f"aux_{idx+1}", attr=dist_attrs[idx])
            trace_blocks.append(
                f"[Step {step_num}] TOOL_CALL name={dtool}\n"
                f"command: {cmd}\n"
                f"stdout: {spec.result_field}={dist_ids[idx]} | {spec.attr_field}={dist_attrs[idx]} | status=ok"
            )
        elif read_idx < len(chunks):
            chunk = chunks[read_idx]
            read_idx += 1
            step_num += 1
            trace_blocks.append(
                f"[Step {step_num}] TOOL_CALL name=read_file\n"
                f"path: workspace/context_part_{read_idx:02d}.txt\n"
                f"stdout:\n{chunk}"
            )

    dtools_text = ", ".join(f"`{t}`" for t in spec.distractor_tools)
    excl = f"Count only `TOOL_CALL name={spec.target_tool}` steps; ignore {dtools_text} and `read_file` calls."
    q = build_ordinal_question(
        rng,
        task_type=task_type,
        target_plural=f"`{spec.target_tool}` tool calls",
        target_singular=f"`{spec.target_tool}` tool call",
        answer_noun=spec.result_field,
        answers=target_ids,
        anchors=target_attrs,
        anchor_phrase_fn=lambda a: f"the `{spec.target_tool}` tool call targeting `{a}`",
        exclusion_note=excl,
        ignore_case=False,
    )
    prompt = (
        f"Below is an execution trace from a software-engineering agent inspecting a {domain} workspace.\n\n"
        f"<agent_trace>\n" + "\n\n".join(trace_blocks) + "\n</agent_trace>\n\n"
        f"{q['question']}"
    )
    return {
        "regime": "inserted",
        "format": "agent_trace",
        "domain": domain,
        "category": spec.key,
        "placement": placement,
        "task_type": task_type,
        "num_instances": num_instances,
        "num_distractors": len(dist_slots),
        "messages": [{"role": "user", "content": prompt}],
        "expected": q["expected"],
        "gold_answer": q["gold_answer"],
        "ignore_case": q["ignore_case"],
        "target_ordinal": q["target_ordinal"],
        "target_position_frac": q["target_position_frac"],
        "all_instance_answers": target_ids,
        "distractor_answers": dist_ids[: len(dist_slots)],
    }


# ---------------------------------------------------------------------------
# Generators: MINED (programmatically extracted from real #162 documents)
# ---------------------------------------------------------------------------

def _ast_calls_bare_name(node: ast.AST, func_name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == func_name:
            return True
    return False


def _ast_has_method_call(node: ast.AST, attr_name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == attr_name:
            return True
    return False


def _ast_raises_exception(node: ast.AST, exc_name: str) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Raise) and sub.exc is not None:
            exc = sub.exc
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id == exc_name:
                return True
            if isinstance(exc, ast.Name) and exc.id == exc_name:
                return True
    return False


def _ast_has_try_except(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Try) and bool(sub.handlers) for sub in ast.walk(node))


def _ast_has_try_without_except_or_trystar(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Try) and not sub.handlers:
            return True
        if hasattr(ast, "TryStar") and isinstance(sub, ast.TryStar):
            return True
    return False


def _ast_has_conditional_module_def(tree: ast.Module) -> bool:
    """Return True if any def/async def exists inside a non-class top-level block (if/try/with/etc.)."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return True
    return False


def _ast_has_decorator(node: ast.FunctionDef, dec_name: str) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == dec_name:
            return True
    return False


def _ast_has_nested_def(node: ast.FunctionDef) -> bool:
    for sub in ast.walk(node):
        if sub is not node and isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return True
    return False


def parse_crossrepo_files(text: str) -> list[tuple[str, str]]:
    """Split a #162 crossrepo document into (filepath, content) pairs."""
    # Pattern observed in probe: "Repository: ...\n\nFile: path/to/file.py\n..."
    parts = re.split(r"(?m)^File:\s+(\S+)\s*\n", text)
    if len(parts) < 3:
        return []
    files: list[tuple[str, str]] = []
    for i in range(1, len(parts) - 1, 2):
        fpath = parts[i].strip()
        body = parts[i + 1]
        # Strip trailing next-Repository header if attached to the end of body.
        body = re.split(r"(?m)^Repository:\s+\S+\s*$", body)[0].strip()
        if fpath and body:
            files.append((fpath, body))
    return files


def generate_mined_crossrepo_task(
    rng: random.Random,
    *,
    raw_doc: str,
    target_tokens: int,
    task_type: str,
    fmt: str,
    preparsed_files: list[tuple[str, str]] | None = None,
    ast_cache: dict[str, ast.Module | None] | None = None,
    doc_key: str = "",
) -> dict[str, Any] | None:
    """Mine unambiguous Python AST functions or file-level predicates from #162 cross-repo docs."""
    files = preparsed_files if preparsed_files is not None else parse_crossrepo_files(raw_doc)
    if len(files) < 4:
        return None

    def _get_ast(fp: str, body: str) -> ast.Module | None:
        ckey = f"{doc_key}:{fp}"
        if ast_cache is not None and ckey in ast_cache:
            return ast_cache[ckey]
        try:
            tree = ast.parse(body)
        except SyntaxError:
            tree = None
        if ast_cache is not None:
            ast_cache[ckey] = tree
        return tree

    # Slice contiguous files to approximate target_tokens.
    target_chars = int(target_tokens * 3.8)
    start_idx = rng.randint(0, max(0, len(files) - 4))
    selected: list[tuple[str, str]] = []
    acc = 0
    for fpath, body in files[start_idx:]:
        selected.append((fpath, body))
        acc += len(fpath) + len(body) + 16
        if acc >= target_chars:
            break
    if acc < int(target_chars * 0.55) or len(selected) < 3:
        return None

    # Ensure file paths are pairwise unique in the slice.
    if len({fp for fp, _ in selected}) != len(selected):
        return None

    # Try two crisp mined sub-families: (1) Python AST top-level functions, (2) file-level imports/classes.
    strategies = ["ast_func", "file_pred"]
    rng.shuffle(strategies)

    for strat in strategies:
        if strat == "ast_func":
            # Parse all .py files in selected slice; require every .py file to parse cleanly so there are no silent misses.
            py_files = [(fp, body) for fp, body in selected if fp.endswith(".py")]
            if not py_files:
                continue
            parsed_trees: list[tuple[str, ast.Module]] = []
            parse_ok = True
            for fp, body in py_files:
                tree = _get_ast(fp, body)
                if tree is None:
                    parse_ok = False
                    break
                parsed_trees.append((fp, tree))
            if not parse_ok:
                continue

            # Reject if any file has async top-level functions or conditional module-level defs (if/try def).
            if any(isinstance(node, ast.AsyncFunctionDef) for _, tree in parsed_trees for node in tree.body):
                continue
            if any(_ast_has_conditional_module_def(tree) for _, tree in parsed_trees):
                continue
            # Keep total top-level function count tractable so reasoning models don't truncate scanning 200+ defs.
            total_top_defs = sum(
                1 for _, tree in parsed_trees for node in tree.body if isinstance(node, ast.FunctionDef)
            )
            if total_top_defs > 100:
                continue

            # Candidate predicates over top-level `def` functions (explicitly excluding class methods).
            predicates = [
                (
                    "python_topdef_open",
                    "top-level `def` functions that call `open(...)`",
                    "top-level `def` function that calls `open(...)`",
                    lambda fn: _ast_calls_bare_name(fn, "open"),
                    lambda fn: _ast_has_method_call(fn, "open"),
                ),
                (
                    "python_topdef_raise_valueerror",
                    "top-level `def` functions that raise `ValueError`",
                    "top-level `def` function that raises `ValueError`",
                    lambda fn: _ast_raises_exception(fn, "ValueError"),
                    lambda fn: False,
                ),
                (
                    "python_topdef_raise_typeerror",
                    "top-level `def` functions that raise `TypeError`",
                    "top-level `def` function that raises `TypeError`",
                    lambda fn: _ast_raises_exception(fn, "TypeError"),
                    lambda fn: False,
                ),
                (
                    "python_topdef_isinstance",
                    "top-level `def` functions that call `isinstance(...)`",
                    "top-level `def` function that calls `isinstance(...)`",
                    lambda fn: _ast_calls_bare_name(fn, "isinstance"),
                    lambda fn: False,
                ),
                (
                    "python_topdef_try_except",
                    "top-level `def` functions that contain a `try`/`except` block",
                    "top-level `def` function that contains a `try`/`except` block",
                    _ast_has_try_except,
                    _ast_has_try_without_except_or_trystar,
                ),
            ]
            rng.shuffle(predicates)
            for pred_key, plural_desc, sing_desc, match_fn, ambig_fn in predicates:
                matched_names: list[str] = []
                matched_files: list[str] = []
                all_top_names: list[str] = []
                ambiguous = False
                for fp, tree in parsed_trees:
                    # Also ensure no class method matches the predicate if we only ask for top-level defs?
                    # Even cleaner: explicitly state "top-level `def` functions (not methods inside classes)"
                    # AND reject files where nested defs match to eliminate edge-case ambiguity.
                    for node in tree.body:
                        if isinstance(node, ast.FunctionDef):
                            all_top_names.append(node.name)
                            if ambig_fn(node):
                                ambiguous = True
                                break
                            if match_fn(node):
                                if _ast_has_nested_def(node):
                                    ambiguous = True
                                    break
                                matched_names.append(node.name)
                                matched_files.append(fp)
                    if ambiguous:
                        break
                if ambiguous:
                    continue
                if not (2 <= len(matched_names) <= 16):
                    continue
                if len(set(matched_names)) != len(matched_names):
                    continue
                if any("," in nm or "\n" in nm or "{" in nm or "}" in nm for nm in matched_names):
                    continue
                non_matching = [nm for nm in all_top_names if nm not in set(matched_names)]
                excl = "Consider only top-level `def` functions (at module indentation 0, not methods inside classes)."
                q = build_ordinal_question(
                    rng,
                    task_type=task_type,
                    target_plural=plural_desc,
                    target_singular=sing_desc,
                    answer_noun="function name",
                    answers=matched_names,
                    anchors=None,
                    anchor_phrase_fn=None,
                    exclusion_note=excl,
                    ignore_case=False,
                )
                return _format_mined_code_output(
                    rng,
                    selected=selected,
                    fmt=fmt,
                    domain="crossrepo",
                    category=pred_key,
                    task_type=task_type,
                    q=q,
                    answers=matched_names,
                    distractors=non_matching[:8],
                )

        if strat == "file_pred":
            # Crisp file-level predicates on the cross-repo files (100% verifiable by reading file headers & top imports/classes).
            py_parsed: list[tuple[str, str, ast.Module | None]] = []
            for fp, body in selected:
                if fp.endswith(".py"):
                    py_parsed.append((fp, body, _get_ast(fp, body)))
                else:
                    py_parsed.append((fp, body, None))
            # Only run AST-backed file predicates if every .py file parsed cleanly.
            if any(fp.endswith(".py") and tree is None for fp, _, tree in py_parsed):
                continue

            def _has_direct_import_mod(tree: ast.Module | None, mod: str) -> bool:
                if tree is None:
                    return False
                for node in tree.body:
                    if isinstance(node, ast.Import) and any(a.name == mod for a in node.names):
                        return True
                return False

            def _has_ambiguous_import_mod(tree: ast.Module | None, mod: str) -> bool:
                """True if mod is imported via `from mod import`, `import mod.sub`, or inside if/try/def/class."""
                if tree is None:
                    return False
                top_direct_ids = {id(n) for n in tree.body if isinstance(n, ast.Import)}
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for a in node.names:
                            if a.name == mod:
                                if id(node) not in top_direct_ids:
                                    return True
                            elif a.name.startswith(f"{mod}."):
                                return True
                    elif isinstance(node, ast.ImportFrom) and node.module and (
                        node.module == mod or node.module.startswith(f"{mod}.")
                    ):
                        return True
                return False

            def _defines_class(tree: ast.Module | None) -> bool:
                return tree is not None and any(isinstance(node, ast.ClassDef) for node in tree.body)

            def _has_conditional_class(tree: ast.Module | None) -> bool:
                if tree is None:
                    return False
                for stmt in tree.body:
                    if isinstance(stmt, ast.ClassDef):
                        continue
                    if any(isinstance(sub, ast.ClassDef) for sub in ast.walk(stmt)):
                        return True
                return False

            file_preds = [
                (
                    "crossrepo_file_defines_class",
                    "files that define at least one top-level Python `class`",
                    "file that defines at least one top-level Python `class`",
                    _defines_class,
                    _has_conditional_class,
                ),
                (
                    "crossrepo_file_imports_os",
                    "files with a top-level `import os` statement",
                    "file with a top-level `import os` statement",
                    lambda t: _has_direct_import_mod(t, "os"),
                    lambda t: _has_ambiguous_import_mod(t, "os"),
                ),
                (
                    "crossrepo_file_imports_re",
                    "files with a top-level `import re` statement",
                    "file with a top-level `import re` statement",
                    lambda t: _has_direct_import_mod(t, "re"),
                    lambda t: _has_ambiguous_import_mod(t, "re"),
                ),
                (
                    "crossrepo_file_imports_sys",
                    "files with a top-level `import sys` statement",
                    "file with a top-level `import sys` statement",
                    lambda t: _has_direct_import_mod(t, "sys"),
                    lambda t: _has_ambiguous_import_mod(t, "sys"),
                ),
                (
                    "crossrepo_file_imports_json",
                    "files with a top-level `import json` statement",
                    "file with a top-level `import json` statement",
                    lambda t: _has_direct_import_mod(t, "json"),
                    lambda t: _has_ambiguous_import_mod(t, "json"),
                ),
                (
                    "crossrepo_file_imports_typing",
                    "files with a top-level `import typing` statement",
                    "file with a top-level `import typing` statement",
                    lambda t: _has_direct_import_mod(t, "typing"),
                    lambda t: _has_ambiguous_import_mod(t, "typing"),
                ),
            ]
            rng.shuffle(file_preds)
            for pred_key, plural_desc, sing_desc, pred_fn, ambig_fn in file_preds:
                if any(ambig_fn(tree) for _, _, tree in py_parsed):
                    continue
                matched_paths = [fp for fp, _, tree in py_parsed if pred_fn(tree)]
                non_matched = [fp for fp, _, tree in py_parsed if not pred_fn(tree)]
                if not (2 <= len(matched_paths) <= 16):
                    continue
                if any("," in p or "\n" in p or "{" in p or "}" in p for p in matched_paths):
                    continue
                excl = (
                    "Use the exact file path shown after `File: `."
                    if task_type != "count"
                    else "Count only files whose top-level statements (at indentation 0) satisfy the condition."
                )
                q = build_ordinal_question(
                    rng,
                    task_type=task_type,
                    target_plural=plural_desc,
                    target_singular=sing_desc,
                    answer_noun="file path",
                    answers=matched_paths,
                    anchors=None,
                    anchor_phrase_fn=None,
                    exclusion_note=excl,
                    ignore_case=False,
                )
                return _format_mined_code_output(
                    rng,
                    selected=selected,
                    fmt=fmt,
                    domain="crossrepo",
                    category=pred_key,
                    task_type=task_type,
                    q=q,
                    answers=matched_paths,
                    distractors=non_matched[:8],
                )
    return None


def _format_mined_code_output(
    rng: random.Random,
    *,
    selected: list[tuple[str, str]],
    fmt: str,
    domain: str,
    category: str,
    task_type: str,
    q: dict[str, Any],
    answers: list[str],
    distractors: list[str],
) -> dict[str, Any]:
    if fmt == "agent_trace":
        blocks = []
        for idx, (fp, body) in enumerate(selected, start=1):
            blocks.append(f"[Step {idx}] TOOL_CALL name=read_file\nFile: {fp}\nstdout:\n{body}")
        prompt = (
            "Below is an agent inspection trace containing files read from a repository.\n\n"
            "<agent_trace>\n" + "\n\n".join(blocks) + "\n</agent_trace>\n\n"
            f"{q['question']}"
        )
        messages = [{"role": "user", "content": prompt}]
    elif fmt == "chat":
        messages = [
            {
                "role": "system",
                "content": "You are a code-review assistant. The user will share source files from a repository one by one.",
            }
        ]
        # Group into at most 24 turns so chat stays clean even for 40-file slices.
        group_size = max(1, math.ceil(len(selected) / 20))
        turn_no = 0
        for i in range(0, len(selected), group_size):
            turn_no += 1
            group = selected[i : i + group_size]
            content = "\n\n".join(f"File: {fp}\n{body}" for fp, body in group)
            messages.append({"role": "user", "content": f"Repository batch {turn_no}:\n\n{content}"})
            messages.append({"role": "assistant", "content": f"Received batch {turn_no} ({len(group)} file(s))."})
        messages.append({"role": "user", "content": q["question"]})
    else:
        doc_text = "\n\n".join(f"File: {fp}\n{body}" for fp, body in selected)
        prompt = (
            "Inspect the following multi-file repository context carefully.\n\n"
            f"<repository>\n{doc_text}\n</repository>\n\n"
            f"{q['question']}"
        )
        messages = [{"role": "user", "content": prompt}]
        fmt = "document"

    return {
        "regime": "mined",
        "format": fmt,
        "domain": domain,
        "category": category,
        "placement": "natural",
        "task_type": task_type,
        "num_instances": len(answers),
        "num_distractors": len(distractors),
        "messages": messages,
        "expected": q["expected"],
        "gold_answer": q["gold_answer"],
        "ignore_case": q["ignore_case"],
        "target_ordinal": q["target_ordinal"],
        "target_position_frac": q["target_position_frac"],
        "all_instance_answers": answers,
        "distractor_answers": distractors,
    }


def _compile_word_patterns(terms: tuple[str, ...], case_sensitive: bool) -> list[tuple[str, re.Pattern[str]]]:
    flags = 0 if case_sensitive else re.IGNORECASE
    # Sort longest first so multi-word names match before substrings.
    return [(t, re.compile(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", flags)) for t in sorted(terms, key=len, reverse=True)]


_STATES_ALT = "|".join(re.escape(s) for s in sorted(UNAMBIGUOUS_US_STATES, key=len, reverse=True))
STATE_RE_CS = re.compile(rf"(?<![A-Za-z0-9_])({_STATES_ALT})(?![A-Za-z0-9_])")
STATE_RE_CI = re.compile(rf"(?<![A-Za-z0-9_])({_STATES_ALT})(?![A-Za-z0-9_])", re.IGNORECASE)
STATE_SUBSTR_RE = re.compile(rf"(?i)(?:{_STATES_ALT})")


def generate_mined_prose_task(
    rng: random.Random,
    *,
    paragraphs: list[str],
    task_type: str,
    fmt: str,
) -> dict[str, Any] | None:
    """Mine strictly unambiguous natural prose instances (US states, Month YYYY dates, ISO dates)."""
    if not (8 <= len(paragraphs) <= 180):
        return None

    miners = ["us_states", "month_year", "iso_date"]
    rng.shuffle(miners)
    joined = "\n".join(paragraphs)

    for kind in miners:
        if kind == "us_states":
            # Reject slice if any ambiguous state/hyphenated state/demonym/river-city qualifier appears anywhere.
            if AMBIGUOUS_STATE_REGEX.search(joined) or STATE_PLACE_QUALIFIER_RE.search(joined):
                continue
            matched: list[str] = []
            ambig = False
            for para in paragraphs:
                hits_cs = list(dict.fromkeys(m.group(1) for m in STATE_RE_CS.finditer(para)))
                hits_ci = list(dict.fromkeys(m.group(1).casefold() for m in STATE_RE_CI.finditer(para)))
                if len(hits_cs) != len(hits_ci):
                    ambig = True
                    break
                # Also reject if a state string appears inside a longer word (e.g. Californian / Virginian).
                if not hits_cs and STATE_SUBSTR_RE.search(para):
                    ambig = True
                    break
                if len(hits_cs) > 1:
                    ambig = True
                    break
                if len(hits_cs) == 1:
                    matched.append(hits_cs[0])
            if ambig or not (2 <= len(matched) <= 16) or len(set(matched)) != len(matched):
                continue
            q = build_ordinal_question(
                rng,
                task_type=task_type,
                target_plural="paragraphs that name a U.S. state",
                target_singular="paragraph that names a U.S. state",
                answer_noun="U.S. state name",
                answers=matched,
                anchors=None,
                anchor_phrase_fn=None,
                exclusion_note="Each matching paragraph names a distinct U.S. state.",
                ignore_case=True,
            )
            return _format_mined_prose_output(rng, paragraphs=paragraphs, fmt=fmt, category="mined_us_states", task_type=task_type, q=q, answers=matched)

        if kind == "month_year":
            # Reject borderline dates (day-before-month, comma between month & year, "Month of YYYY", ranges)
            # and heavy court-docket day-date chatter (>12 day-dates) that triggers 8K reasoning loops.
            if AMBIG_MONTH_DATE_RE.search(joined):
                continue
            if len(DAY_DATE_DISTRACTOR_RE.findall(joined)) > 12:
                continue
            matched = []
            ambig = False
            for para in paragraphs:
                hits = [f"{m.group(1)} {m.group(2)}" for m in MONTH_YEAR_RE.finditer(para)]
                uniq = list(dict.fromkeys(hits))
                if len(uniq) > 1:
                    ambig = True
                    break
                if len(uniq) == 1:
                    matched.append(uniq[0])
            if ambig or not (2 <= len(matched) <= 16) or len(set(matched)) != len(matched):
                continue
            q = build_ordinal_question(
                rng,
                task_type=task_type,
                target_plural="paragraphs that contain a `<Month> <YYYY>` date (full English month name followed directly by a 4-digit year, such as `March 1894`)",
                target_singular="paragraph that contains a `<Month> <YYYY>` date (full English month name followed directly by a 4-digit year, such as `March 1894`)",
                answer_noun="`<Month> <YYYY>` date",
                answers=matched,
                anchors=None,
                anchor_phrase_fn=None,
                exclusion_note="Ignore abbreviated months or dates with a day number before or after the month.",
                ignore_case=True,
            )
            return _format_mined_prose_output(rng, paragraphs=paragraphs, fmt=fmt, category="mined_month_year", task_type=task_type, q=q, answers=matched)

        if kind == "iso_date":
            # Strictly unambiguous ISO-8601 dates (YYYY-MM-DD, not part of timestamps).
            if AMBIG_ISO_LIKE_RE.search(joined):
                continue
            matched = []
            ambig = False
            for para in paragraphs:
                hits = [m.group(1) for m in ISO_DATE_RE.finditer(para)]
                uniq = list(dict.fromkeys(hits))
                if len(uniq) > 1:
                    ambig = True
                    break
                if len(uniq) == 1:
                    matched.append(uniq[0])
            if ambig or not (2 <= len(matched) <= 16) or len(set(matched)) != len(matched):
                continue
            q = build_ordinal_question(
                rng,
                task_type=task_type,
                target_plural="paragraphs that contain an ISO date in `YYYY-MM-DD` format",
                target_singular="paragraph that contains an ISO date in `YYYY-MM-DD` format",
                answer_noun="`YYYY-MM-DD` date",
                answers=matched,
                anchors=None,
                anchor_phrase_fn=None,
                exclusion_note="Consider only exact `YYYY-MM-DD` dates.",
                ignore_case=False,
            )
            return _format_mined_prose_output(rng, paragraphs=paragraphs, fmt=fmt, category="mined_iso_date", task_type=task_type, q=q, answers=matched)

    return None


def _format_mined_prose_output(
    rng: random.Random,
    *,
    paragraphs: list[str],
    fmt: str,
    category: str,
    task_type: str,
    q: dict[str, Any],
    answers: list[str],
) -> dict[str, Any]:
    if fmt == "chat":
        messages = [
            {
                "role": "system",
                "content": "You are a reading-comprehension assistant. The user will share paragraphs of a long document across turns.",
            }
        ]
        group_size = max(1, math.ceil(len(paragraphs) / 18))
        batch_no = 0
        for i in range(0, len(paragraphs), group_size):
            batch_no += 1
            grp = paragraphs[i : i + group_size]
            messages.append({"role": "user", "content": f"Document segment {batch_no}:\n\n" + "\n\n".join(grp)})
            messages.append({"role": "assistant", "content": f"Read segment {batch_no} ({len(grp)} paragraphs)."})
        messages.append({"role": "user", "content": q["question"]})
    else:
        doc_text = "\n\n".join(paragraphs)
        prompt = (
            "Read the following document carefully. Paragraphs are separated by blank lines.\n\n"
            f"<document>\n{doc_text}\n</document>\n\n"
            f"{q['question']}"
        )
        messages = [{"role": "user", "content": prompt}]
        fmt = "document"

    return {
        "regime": "mined",
        "format": fmt,
        "domain": "prose",
        "category": category,
        "placement": "natural",
        "task_type": task_type,
        "num_instances": len(answers),
        "num_distractors": 0,
        "messages": messages,
        "expected": q["expected"],
        "gold_answer": q["gold_answer"],
        "ignore_case": q["ignore_case"],
        "target_ordinal": q["target_ordinal"],
        "target_position_frac": q["target_position_frac"],
        "all_instance_answers": answers,
        "distractor_answers": [],
    }


# ---------------------------------------------------------------------------
# Programmatic verifyit grader verification (oracle, copy-last, copy-random, distractor, empty)
# ---------------------------------------------------------------------------

def grade_reply_with_verifyit(
    expected: list[str], ignore_case: bool, reply: str
) -> float:
    """Exact parity with verifyit.modes.grade_exact.grade (checks last \\boxed{} then raw text)."""
    spec = ExactSpec(
        expected=tuple(expected),
        ignore_case=ignore_case,
        ignore_whitespace=True,
        ordered=True,
        strip_outer_whitespace=True,
        substring=False,
        empty_output=EmptyOutputPolicy.ZERO,
    )
    boxed = extract_boxed(reply)
    candidates = [boxed, reply] if boxed is not None else [reply]
    res = grade_exact_candidate(spec, candidates[0])
    if res.reward or len(candidates) == 1:
        return res.reward
    return grade_exact_candidate(spec, candidates[1]).reward


def verify_all_rows(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """Run exhaustive grader checks on 100% of built rows."""
    rng = random.Random(seed + 999)
    stats: dict[str, Any] = {
        "total_rows": len(rows),
        "oracle_bare_pass": 0,
        "oracle_boxed_pass": 0,
        "oracle_prose_boxed_pass": 0,
        "empty_score_zero": 0,
        "copy_last_coincides": 0,
        "copy_last_coincides_score1": 0,
        "copy_last_differs": 0,
        "copy_last_differs_score0": 0,
        "copy_random_coincides": 0,
        "copy_random_coincides_score1": 0,
        "copy_random_differs": 0,
        "copy_random_differs_score0": 0,
        "distractor_total": 0,
        "distractor_score0": 0,
        "ordered_list_total": 0,
        "ordered_list_reversed_score0": 0,
        "ordered_list_truncated_score0": 0,
        "failures": [],
    }

    for row in rows:
        expected = json.loads(row["expected_json"])
        ignore_case = bool(row["ignore_case"])
        gold = row["gold_answer"]
        all_inst = json.loads(row["all_instance_answers_json"])
        distractors = json.loads(row["distractor_answers_json"])
        tid = row["task_id"]

        # 0. Inserted-instance presence & exact order integrity check (prevents silent slot drops).
        if row["regime"] == "inserted":
            msgs = json.loads(row["messages_json"])
            # Exclude final question turn in chat/doc? Wait: for doc/agent_trace, user[0] contains context + question
            # (question never prints target_ids except possibly anchor in relative if no separate attr, but inserted
            # tasks always anchor on attr, never on item_id!). For chat, user[:-1] contains all inserted items.
            user_ctx = "\n".join(m["content"] for m in (msgs[:-1] if len(msgs) > 1 else msgs) if m["role"] == "user")
            prev_pos = -1
            for inst_id in all_inst:
                cnt = user_ctx.count(inst_id)
                pos = user_ctx.find(inst_id)
                if cnt != 1 or pos <= prev_pos:
                    stats["failures"].append((tid, f"inserted_integrity:{inst_id}:cnt={cnt}:pos={pos}:prev={prev_pos}", 0.0))
                    break
                prev_pos = pos

        # 1. Oracle checks (bare, boxed, reasoning + boxed)
        r_bare = grade_reply_with_verifyit(expected, ignore_case, gold)
        r_boxed = grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{gold}}}")
        r_prose = grade_reply_with_verifyit(expected, ignore_case, f"After reviewing the context, the answer is \\boxed{{{gold}}}.")
        if r_bare == 1.0:
            stats["oracle_bare_pass"] += 1
        else:
            stats["failures"].append((tid, "oracle_bare", r_bare))
        if r_boxed == 1.0:
            stats["oracle_boxed_pass"] += 1
        else:
            stats["failures"].append((tid, "oracle_boxed", r_boxed))
        if r_prose == 1.0:
            stats["oracle_prose_boxed_pass"] += 1
        else:
            stats["failures"].append((tid, "oracle_prose_boxed", r_prose))

        # 2. Empty reply check
        r_empty = grade_reply_with_verifyit(expected, ignore_case, "")
        if r_empty == 0.0:
            stats["empty_score_zero"] += 1
        else:
            stats["failures"].append((tid, "empty", r_empty))

        # 3. Copy-the-last-instance baseline
        last_ans = all_inst[-1]
        last_coincides = (
            len(expected) == 1
            and (last_ans.casefold() == expected[0].casefold() if ignore_case else last_ans == expected[0])
        )
        r_last = grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{last_ans}}}")
        if last_coincides:
            stats["copy_last_coincides"] += 1
            if r_last == 1.0:
                stats["copy_last_coincides_score1"] += 1
            else:
                stats["failures"].append((tid, "copy_last_coincides", r_last))
        else:
            stats["copy_last_differs"] += 1
            if r_last == 0.0:
                stats["copy_last_differs_score0"] += 1
            else:
                stats["failures"].append((tid, "copy_last_differs", r_last))

        # 4. Copy-a-random-instance baseline
        rand_ans = rng.choice(all_inst)
        rand_coincides = (
            len(expected) == 1
            and (rand_ans.casefold() == expected[0].casefold() if ignore_case else rand_ans == expected[0])
        )
        r_rand = grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{rand_ans}}}")
        if rand_coincides:
            stats["copy_random_coincides"] += 1
            if r_rand == 1.0:
                stats["copy_random_coincides_score1"] += 1
            else:
                stats["failures"].append((tid, "copy_random_coincides", r_rand))
        else:
            stats["copy_random_differs"] += 1
            if r_rand == 0.0:
                stats["copy_random_differs_score0"] += 1
            else:
                stats["failures"].append((tid, "copy_random_differs", r_rand))

        # 5. Copy-a-distractor baseline (must ALWAYS score 0)
        if distractors:
            stats["distractor_total"] += 1
            d_ans = rng.choice(distractors)
            r_dist = grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{d_ans}}}")
            if r_dist == 0.0:
                stats["distractor_score0"] += 1
            else:
                stats["failures"].append((tid, "copy_distractor", r_dist))

        # 6. Ordered-list order sensitivity checks
        if row["task_type"] == "ordered_list":
            stats["ordered_list_total"] += 1
            rev = ", ".join(reversed(expected))
            trunc = ", ".join(expected[:-1])
            if grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{rev}}}") == 0.0:
                stats["ordered_list_reversed_score0"] += 1
            else:
                stats["failures"].append((tid, "ordered_list_reversed", 1.0))
            if grade_reply_with_verifyit(expected, ignore_case, f"\\boxed{{{trunc}}}") == 0.0:
                stats["ordered_list_truncated_score0"] += 1
            else:
                stats["failures"].append((tid, "ordered_list_truncated", 1.0))

    stats["copy_last_overall_rate"] = round(
        stats["copy_last_coincides_score1"] / max(1, len(rows)), 4
    )
    stats["copy_random_overall_rate"] = round(
        stats["copy_random_coincides_score1"] / max(1, len(rows)), 4
    )
    stats["failure_count"] = len(stats["failures"])
    stats["failures"] = stats["failures"][:20]
    return stats


# ---------------------------------------------------------------------------
# Loading #162 documents in-region from Levanter TreeCache
# ---------------------------------------------------------------------------

@dataclass
class HaystackDoc:
    component: str
    doc_key: str
    domain: str
    split: str  # deterministic train vs eval partition
    text: str
    tokens: int


def assign_doc_split(doc_key: str, eval_frac: float = 0.12) -> str:
    h = int(hashlib.sha256(f"lc-ordinality-split:{doc_key}".encode()).hexdigest()[:8], 16)
    return "eval" if (h / 0xFFFFFFFF) < eval_frac else "train"


def load_haystacks_from_r4(
    seed: int,
    *,
    docs_per_prose_comp: int = 160,
    docs_per_code_comp: int = 120,
    docs_per_crossrepo_comp: int = 450,
) -> tuple[list[HaystackDoc], Any]:
    import numpy as np
    from levanter.store.cache import TreeCache
    from rigging.filesystem.factory import open_url
    from transformers import AutoTokenizer

    with open_url(MANIFEST_URL, "r") as handle:
        manifest = json.loads(handle.read())
    tok_name = manifest["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(tok_name)

    comp_dirs: dict[str, str] = {}
    for name, comp in manifest["components"].items():
        child = comp.get("child", comp)
        cdir = child.get("cache_dir")
        if cdir:
            comp_dirs[name] = cdir

    rng = random.Random(seed)
    exemplar = {"input_ids": np.array([0], dtype=np.int32)}
    docs: list[HaystackDoc] = []

    plan: list[tuple[str, str, int]] = []
    for c in PROSE_COMPONENTS:
        if c in comp_dirs:
            plan.append((c, "prose", docs_per_prose_comp))
    for c in CODE_COMPONENTS:
        if c in comp_dirs:
            plan.append((c, "code", docs_per_code_comp))
    for c in CROSSREPO_COMPONENTS:
        if c in comp_dirs:
            plan.append((c, "crossrepo", docs_per_crossrepo_comp))

    for comp_name, domain, quota in plan:
        cdir = comp_dirs[comp_name]
        try:
            cache = TreeCache.load(cdir, exemplar)
            n_rows = len(cache)
            if n_rows == 0:
                continue
            take = min(quota, n_rows)
            indices = sorted(rng.sample(range(n_rows), take))
            # Read in chunks of 64 to keep memory flat.
            loaded = 0
            for start in range(0, len(indices), 64):
                batch_idx = indices[start : start + 64]
                rows = cache.get_batch_sync(batch_idx)
                for row_idx, row in zip(batch_idx, rows, strict=True):
                    ids = row["input_ids"]
                    tok_len = int(len(ids))
                    if tok_len < 5_000:
                        continue
                    # Cap decoding at 140k tokens so huge 240k docs stay fast.
                    decode_ids = ids[:140_000]
                    text = tokenizer.decode(
                        decode_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if domain == "prose" and not is_clean_english_text(text):
                        continue
                    dkey = f"{comp_name}:{row_idx}"
                    docs.append(
                        HaystackDoc(
                            component=comp_name,
                            doc_key=dkey,
                            domain=domain,
                            split=assign_doc_split(dkey),
                            text=text,
                            tokens=min(tok_len, 140_000),
                        )
                    )
                    loaded += 1
            print(f"[LOAD] {comp_name} ({domain}): {loaded}/{take} kept (pool={n_rows})")
        except Exception as exc:
            print(f"[WARN] Failed loading {comp_name} ({cdir}): {exc}")

    return docs, tokenizer


def count_messages_tokens(tokenizer: Any, messages: list[dict[str, str]]) -> int:
    text = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages)
    if tokenizer is None:
        return max(1, int(len(text) / 3.8))
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_split(
    split_name: str,
    target_count: int,
    docs: list[HaystackDoc],
    tokenizer: Any,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + (0 if split_name == "train" else 7777))
    prose_docs = [d for d in docs if d.domain == "prose"]
    code_docs = [d for d in docs if d.domain == "code"]
    crossrepo_docs = [d for d in docs if d.domain == "crossrepo"]

    # Pre-split prose paragraphs and code blocks once per doc for speed.
    prose_paras = {d.doc_key: split_clean_paragraphs(d.text) for d in prose_docs}
    prose_docs = [d for d in prose_docs if len(prose_paras[d.doc_key]) >= 14]
    code_blocks = {d.doc_key: split_code_blocks(d.text) for d in code_docs}
    code_docs = [d for d in code_docs if len(code_blocks[d.doc_key]) >= 12]
    cross_blocks = {d.doc_key: split_code_blocks(d.text) for d in crossrepo_docs}
    cross_files = {d.doc_key: parse_crossrepo_files(d.text) for d in crossrepo_docs}
    cross_ast_cache: dict[str, ast.Module | None] = {}
    crossrepo_docs = [d for d in crossrepo_docs if len(cross_blocks[d.doc_key]) >= 12]

    print(
        f"[BUILD {split_name}] usable haystacks: prose={len(prose_docs)} code={len(code_docs)} "
        f"crossrepo={len(crossrepo_docs)} target_rows={target_count}"
    )
    if not prose_docs and not crossrepo_docs and not code_docs:
        raise RuntimeError(f"No usable haystack docs for split {split_name}")

    # Target mix: 60% inserted (20% doc, 20% chat, 20% agent_trace), 40% mined (28% crossrepo, 12% prose).
    quotas = {
        "inserted_document": int(round(target_count * 0.20)),
        "inserted_chat": int(round(target_count * 0.20)),
        "inserted_agent_trace": int(round(target_count * 0.20)),
        "mined_crossrepo": int(round(target_count * 0.28)),
        "mined_prose": target_count
        - int(round(target_count * 0.20)) * 3
        - int(round(target_count * 0.28)),
    }
    if not crossrepo_docs:
        quotas["mined_prose"] += quotas["mined_crossrepo"]
        quotas["mined_crossrepo"] = 0
    if not prose_docs:
        quotas["inserted_document"] += quotas["mined_prose"]
        quotas["mined_prose"] = 0

    rows: list[dict[str, Any]] = []
    seen_prompt_hashes: set[str] = set()
    bucket_names = list(LENGTH_BUCKETS.keys())
    bucket_weights = [LENGTH_BUCKET_WEIGHTS[b] for b in bucket_names]

    def _stitch_segments(
        base_doc: HaystackDoc,
        seg_map: dict[str, list[str]],
        pool: list[HaystackDoc],
        tgt_tok: int,
    ) -> list[str]:
        segs = list(seg_map[base_doc.doc_key])
        used_keys = {base_doc.doc_key}
        need_chars = int(tgt_tok * 4.0)
        tries = 0
        while sum(len(s) for s in segs) < need_chars and len(used_keys) < len(pool) and tries < 8:
            tries += 1
            extra = rng.choice(pool)
            if extra.doc_key in used_keys:
                continue
            used_keys.add(extra.doc_key)
            segs.extend(seg_map[extra.doc_key])
        return segs

    for lane, lane_target in quotas.items():
        if lane_target <= 0:
            continue
        lane_built = 0
        lane_attempts = 0
        max_lane_attempts = max(lane_target * (140 if lane == "mined_prose" else 60), 4000)
        while lane_built < lane_target and lane_attempts < max_lane_attempts:
            lane_attempts += 1
            bucket = rng.choices(bucket_names, weights=bucket_weights, k=1)[0]
            min_tok, tgt_tok, max_tok = LENGTH_BUCKETS[bucket]
            task_type = rng.choices(TASK_TYPES, weights=TASK_TYPE_WEIGHTS, k=1)[0]
            item: dict[str, Any] | None = None
            src_doc: HaystackDoc | None = None

            if lane.startswith("inserted_"):
                fmt = lane.removeprefix("inserted_")
                placement = rng.choice(PLACEMENTS)
                num_inst = sample_instance_count(rng)
                if fmt == "agent_trace":
                    dom_choices = [p for p in ((crossrepo_docs, "crossrepo"), (code_docs, "code"), (prose_docs, "prose")) if p[0]]
                    dom_weights = [0.45, 0.35, 0.20][: len(dom_choices)]
                else:
                    dom_choices = [p for p in ((prose_docs, "prose"), (code_docs, "code"), (crossrepo_docs, "crossrepo")) if p[0]]
                    dom_weights = [0.55, 0.25, 0.20][: len(dom_choices)]
                pool, domain = rng.choices(dom_choices, weights=dom_weights, k=1)[0]
                src_doc = rng.choice(pool)
                if domain == "prose":
                    segs = _stitch_segments(src_doc, prose_paras, prose_docs, tgt_tok)
                elif domain == "code":
                    segs = _stitch_segments(src_doc, code_blocks, code_docs, tgt_tok)
                else:
                    segs = list(cross_blocks[src_doc.doc_key])
                sliced = slice_segments_to_tokens(segs, tgt_tok, rng)
                if fmt == "document":
                    item = generate_inserted_document_task(
                        rng, haystack_segments=sliced, domain=domain, task_type=task_type, placement=placement, num_instances=num_inst
                    )
                elif fmt == "chat":
                    item = generate_inserted_chat_task(
                        rng, haystack_segments=sliced, domain=domain, task_type=task_type, placement=placement, num_instances=num_inst
                    )
                else:
                    item = generate_inserted_agent_trace_task(
                        rng, haystack_segments=sliced, domain=domain, task_type=task_type, placement=placement, num_instances=num_inst
                    )
            elif lane == "mined_crossrepo":
                fmt = rng.choices(("document", "agent_trace", "chat"), weights=(0.45, 0.35, 0.20), k=1)[0]
                src_doc = rng.choice(crossrepo_docs)
                item = generate_mined_crossrepo_task(
                    rng,
                    raw_doc=src_doc.text,
                    target_tokens=tgt_tok,
                    task_type=task_type,
                    fmt=fmt,
                    preparsed_files=cross_files[src_doc.doc_key],
                    ast_cache=cross_ast_cache,
                    doc_key=src_doc.doc_key,
                )
            elif lane == "mined_prose":
                fmt = rng.choices(("document", "chat"), weights=(0.65, 0.35), k=1)[0]
                src_doc = rng.choice(prose_docs)
                paras = _stitch_segments(src_doc, prose_paras, prose_docs, tgt_tok)
                sliced_paras = slice_segments_to_tokens(paras, tgt_tok, rng)
                item = generate_mined_prose_task(rng, paragraphs=sliced_paras, task_type=task_type, fmt=fmt)

            if item is None or src_doc is None:
                continue

            # Fast char-length pre-filter before calling tokenizer.encode.
            approx_chars = sum(len(m["content"]) for m in item["messages"])
            if approx_chars < int(min_tok * 0.45 * 3.2) or approx_chars > int(HARD_MAX_PROMPT_TOKENS * 5.2):
                continue

            ptoks = count_messages_tokens(tokenizer, item["messages"])
            if ptoks < int(min_tok * 0.65) or ptoks > min(HARD_MAX_PROMPT_TOKENS, int(max_tok * 1.12)):
                continue

            actual_bucket = bucket
            for bname, (blo, _, bhi) in LENGTH_BUCKETS.items():
                if blo <= ptoks <= bhi:
                    actual_bucket = bname
                    break
            else:
                if ptoks < 11_000:
                    actual_bucket = "8k"
                elif ptoks < 22_000:
                    actual_bucket = "16k"
                elif ptoks < 44_000:
                    actual_bucket = "32k"
                elif ptoks < 78_000:
                    actual_bucket = "64k"
                else:
                    actual_bucket = "128k"

            messages_json = json.dumps(item["messages"], ensure_ascii=False)
            phash = hashlib.sha256(messages_json.encode()).hexdigest()
            if phash in seen_prompt_hashes:
                continue
            seen_prompt_hashes.add(phash)

            task_id = f"lcord-{split_name}-{len(rows)+1:05d}-{phash[:8]}"
            rows.append(
                {
                    "task_id": task_id,
                    "split": split_name,
                    "regime": item["regime"],
                    "format": item["format"],
                    "task_type": item["task_type"],
                    "domain": item["domain"],
                    "category": item["category"],
                    "placement": item["placement"],
                    "length_bucket": actual_bucket,
                    "prompt_tokens": int(ptoks),
                    "num_instances": int(item["num_instances"]),
                    "num_distractors": int(item["num_distractors"]),
                    "target_ordinal": item["target_ordinal"],
                    "target_position_frac": item["target_position_frac"],
                    "messages_json": messages_json,
                    "expected_json": json.dumps(item["expected"], ensure_ascii=False),
                    "ignore_case": bool(item["ignore_case"]),
                    "gold_answer": str(item["gold_answer"]),
                    "all_instance_answers_json": json.dumps(item["all_instance_answers"], ensure_ascii=False),
                    "distractor_answers_json": json.dumps(item["distractor_answers"], ensure_ascii=False),
                    "source_component": src_doc.component,
                    "source_doc_id": src_doc.doc_key,
                }
            )
            lane_built += 1
            if len(rows) % 500 == 0 or (lane == "mined_prose" and lane_built % 200 == 0):
                print(
                    f"[BUILD {split_name}] {len(rows)}/{target_count} rows built "
                    f"(lane={lane} {lane_built}/{lane_target} in {lane_attempts} attempts)"
                )
        print(f"[BUILD {split_name}] lane={lane}: {lane_built}/{lane_target} in {lane_attempts} attempts")

    rng.shuffle(rows)
    print(f"[BUILD {split_name}] finished {len(rows)}/{target_count} rows total")
    return rows


def select_stratified_teacher_sample(
    rows: list[dict[str, Any]], n_sample: int, seed: int
) -> list[dict[str, Any]]:
    """Select a balanced stratified sample across regime x format x task_type x length_bucket."""
    rng = random.Random(seed + 4242)
    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (row["regime"], row["format"], row["task_type"], row["length_bucket"])
        by_stratum[key].append(row)
    for lst in by_stratum.values():
        rng.shuffle(lst)

    # Interleave inserted and mined strata so both regimes are represented evenly.
    inserted_keys = sorted(k for k in by_stratum if k[0] == "inserted")
    mined_keys = sorted(k for k in by_stratum if k[0] == "mined")
    rng.shuffle(inserted_keys)
    rng.shuffle(mined_keys)
    keys: list[tuple[str, str, str, str]] = []
    for i in range(max(len(inserted_keys), len(mined_keys))):
        if i < len(inserted_keys):
            keys.append(inserted_keys[i])
        if i < len(mined_keys):
            keys.append(mined_keys[i])

    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < n_sample:
        progressed = False
        for key in keys:
            lst = by_stratum[key]
            if idx < len(lst):
                selected.append(lst[idx])
                progressed = True
                if len(selected) >= n_sample:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    toks = sorted(r["prompt_tokens"] for r in rows)
    n_insts = Counter(r["num_instances"] for r in rows)
    pos_fracs = [r["target_position_frac"] for r in rows if r["target_position_frac"] is not None]
    early_share = sum(1 for f in pos_fracs if f <= 0.5) / max(1, len(pos_fracs))
    last_share = sum(1 for r in rows if r["target_ordinal"] is not None and r["target_ordinal"] == r["num_instances"]) / max(1, len(pos_fracs))
    return {
        "count": len(rows),
        "by_regime": dict(Counter(r["regime"] for r in rows)),
        "by_format": dict(Counter(r["format"] for r in rows)),
        "by_task_type": dict(Counter(r["task_type"] for r in rows)),
        "by_domain": dict(Counter(r["domain"] for r in rows)),
        "by_placement": dict(Counter(r["placement"] for r in rows)),
        "by_length_bucket": dict(Counter(r["length_bucket"] for r in rows)),
        "by_category": dict(Counter(r["category"] for r in rows)),
        "num_instances_min_max": [min(n_insts), max(n_insts)] if n_insts else [0, 0],
        "prompt_tokens_p10_p50_p90_max": (
            [toks[len(toks) // 10], toks[len(toks) // 2], toks[(9 * len(toks)) // 10], toks[-1]] if toks else []
        ),
        "early_half_ordinal_share": round(early_share, 4),
        "last_ordinal_share": round(last_share, 4),
        "unique_source_docs": len({r["source_doc_id"] for r in rows}),
    }


def make_local_smoke_docs() -> list[HaystackDoc]:
    """Tiny synthetic haystacks for fast local smoke verification (zero S3 / zero HF)."""
    docs: list[HaystackDoc] = []
    # 1. Mock prose docs with US states, Month YYYY dates, and ISO dates
    states = ["California", "Texas", "Oregon", "Vermont", "Maine", "Colorado", "Nevada", "Idaho"]
    iso_dates = ["2018-03-14", "2019-07-22", "2020-11-05", "2021-02-19", "2022-08-30", "2023-05-11"]
    dates = ["March 1891", "July 1904", "October 1918", "January 1927", "May 1935", "November 1948"]
    filler_p = "The committee reviewed historical survey records from the northern valley across several seasons and recorded detailed archival measurements for preservation. " * 4
    for i in range(6):
        paras = []
        for j in range(120):
            if j in (10, 28, 46, 64, 82, 100):
                idx = (j - 10) // 18
                if i % 3 == 0:
                    paras.append(f"Archive entry {j}: Surveyors traveling through {states[idx]} documented watershed elevations across the basin. {filler_p}")
                elif i % 3 == 1:
                    paras.append(f"Audit log {j}: Filing dated {iso_dates[idx]} confirmed revised harbor regulations for winter freight. {filler_p}")
                else:
                    paras.append(f"Chronicle {j}: In {dates[idx]} the municipal board ratified the revised harbor regulations for winter freight. {filler_p}")
            else:
                paras.append(f"Section {i}-{j}: {filler_p}")
        text = "\n\n".join(paras)
        docs.append(HaystackDoc("mock_prose", f"mock_prose:{i}", "prose", "train" if i < 4 else "eval", text, int(len(text) / 3.8)))

    # 2. Mock crossrepo docs with clean Python files
    for i in range(6):
        files = []
        for fidx in range(18):
            body_lines = [
                "import os" if fidx % 2 == 0 else "import math",
                "import json" if fidx % 3 == 0 else "",
                f"class Handler_{i}_{fidx}:" if fidx % 4 == 0 else "",
                "    pass" if fidx % 4 == 0 else "",
                f"def load_record_{i}_{fidx}(path):",
                "    with open(path) as fh:" if fidx % 3 == 0 else "    if not path:",
                "        return fh.read()" if fidx % 3 == 0 else "        raise ValueError('empty')",
                f"# Padding commentary for module {fidx}: " + ("routine documentation line " * 45),
            ]
            files.append(f"Repository: demo/repo-{i}@abc123\n\nFile: pkg/mod_{i}_{fidx:02d}.py\n" + "\n".join(l for l in body_lines if l))
        text = "\n\n".join(files)
        docs.append(HaystackDoc("mock_crossrepo", f"mock_crossrepo:{i}", "crossrepo", "train" if i < 4 else "eval", text, int(len(text) / 3.8)))

    # 3. Mock code docs
    for i in range(4):
        text = "\n\n".join(f"// Module block {j}\nint compute_{i}_{j}(int x) {{ return x * {j + 1}; }}\n" + ("// comment line\n" * 20) for j in range(90))
        docs.append(HaystackDoc("mock_code", f"mock_code:{i}", "code", "train" if i < 3 else "eval", text, int(len(text) / 3.8)))
    return docs


def write_parquet(url: str, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows)
    if url.startswith("s3://") or url.startswith("gs://"):
        from rigging.filesystem.factory import open_url

        with open_url(url, "wb") as handle:
            pq.write_table(table, handle)
    else:
        path = Path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)


def write_json(url: str, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, indent=2, sort_keys=True)
    if url.startswith("s3://") or url.startswith("gs://"):
        from rigging.filesystem.factory import open_url

        with open_url(url, "w") as handle:
            handle.write(data)
    else:
        path = Path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--train-count", type=int, default=8000)
    parser.add_argument("--eval-count", type=int, default=600)
    parser.add_argument("--teacher-sample-count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke-local", action="store_true")
    args = parser.parse_args()

    if args.smoke_local:
        docs = make_local_smoke_docs()
        tokenizer = None
        train_n, eval_n, teacher_n = 40, 15, 20
    else:
        docs, tokenizer = load_haystacks_from_r4(args.seed)
        train_n, eval_n, teacher_n = args.train_count, args.eval_count, args.teacher_sample_count

    train_docs = [d for d in docs if d.split == "train"]
    eval_docs = [d for d in docs if d.split == "eval"]

    # Hard assertion: zero shared documents between train and eval.
    overlap = {d.doc_key for d in train_docs} & {d.doc_key for d in eval_docs}
    assert not overlap, f"Document leakage between train and eval: {overlap}"

    train_rows = build_split("train", train_n, train_docs, tokenizer, args.seed)
    eval_rows = build_split("eval", eval_n, eval_docs, tokenizer, args.seed)

    # Verify zero prompt or source-doc overlap across splits.
    train_src = {r["source_doc_id"] for r in train_rows}
    eval_src = {r["source_doc_id"] for r in eval_rows}
    assert not (train_src & eval_src), "Source doc overlap detected!"

    train_check = verify_all_rows(train_rows, args.seed)
    eval_check = verify_all_rows(eval_rows, args.seed + 1)
    assert train_check["failure_count"] == 0, f"Train grader verification failures: {train_check['failures']}"
    assert eval_check["failure_count"] == 0, f"Eval grader verification failures: {eval_check['failures']}"

    teacher_sample = select_stratified_teacher_sample(eval_rows + train_rows[:1500], teacher_n, args.seed)

    report = {
        "seed": args.seed,
        "manifest_url": MANIFEST_URL,
        "out_prefix": args.out_prefix,
        "haystacks_loaded": {
            "train_docs": len(train_docs),
            "eval_docs": len(eval_docs),
            "by_domain": dict(Counter(d.domain for d in docs)),
        },
        "train_summary": summarize_split(train_rows),
        "eval_summary": summarize_split(eval_rows),
        "teacher_sample_summary": summarize_split(teacher_sample),
        "train_grader_verification": train_check,
        "eval_grader_verification": eval_check,
    }

    write_parquet(f"{args.out_prefix}/train.parquet", train_rows)
    write_parquet(f"{args.out_prefix}/eval.parquet", eval_rows)
    write_parquet(f"{args.out_prefix}/teacher_sample_{len(teacher_sample)}.parquet", teacher_sample)
    write_json(f"{args.out_prefix}/build_report.json", report)

    print("================ BUILD REPORT ================")
    print(json.dumps(report, indent=2))
    print(f"Wrote outputs to {args.out_prefix}")


if __name__ == "__main__":
    main()
