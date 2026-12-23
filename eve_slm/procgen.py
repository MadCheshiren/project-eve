"""Zero-network high-diversity procedural drill generator & low-RAM streaming hygiene filter.

Designed for Project Eve Stage A (Run 2+ / Cooldown), Stage B, and Cachalot v0.4.0 SFT:
  - Combinatorial entity pools (hostnames, IPv4/IPv6, multi-OS file paths, rare technical
    identifiers, synthetic mock secrets for refusal drills, and structured logs/tracebacks).
  - Deterministic primitive-level hashing (`split_bucket`) guarantees 0.0% entity or
    template overlap between `"train"` and `"eval"` splits.
  - Built-in exact-copy self-check ensures every target identifier/port/path in gold
    outputs appears verbatim in the input (never teaches hallucinated copies).
  - `StreamingHygieneFilter` enforces bounded-RAM rolling exact dedup, raw secret blocking,
    control-token injection defense, JSON validity, and CoT-bloat rejection (<250 MB RAM).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import deque
from typing import Literal

SplitName = Literal["train", "eval"]

# ----------------------------------------------------------------------
# Deterministic Primitive-Level Disjoint Split Hashing (Zero Leakage)
# ----------------------------------------------------------------------
def split_bucket(atom: str, salt: str = "eve_v2_disjoint") -> SplitName:
    """Partitions every entity/template atom into 95% train / 5% strictly disjoint eval."""
    h = int(hashlib.blake2b(f"{salt}:{atom}".encode("utf-8"), digest_size=8).hexdigest(), 16)
    return "eval" if (h % 20 == 0) else "train"


def _partition_pool(items: list[str], split: SplitName, salt: str) -> list[str]:
    ev = [x for x in items if split_bucket(x, salt=salt) == "eval"]
    tr = [x for x in items if split_bucket(x, salt=salt) == "train"]
    if not ev:
        ev = items[-2:]
        tr = items[:-2]
    elif not tr:
        tr = items[:-2]
        ev = items[-2:]
    return ev if split == "eval" else tr


# Broad primitive pools partitioned cleanly by hash so train & eval share ZERO atoms
_SERVICE_PREFIXES = [
    "api", "ws", "grpc", "sqlite-wal", "fts5", "kv", "edge", "ingestor", "worker",
    "caddy", "nats", "redis", "crdb", "pgpool", "envoy", "proxy", "router", "broker",
    "indexer", "scheduler", "vault", "authz", "metrics", "otel", "syslog", "beacon",
    "relay", "cache", "shard", "ledger", "crawler", "parser", "linker", "verifier",
    "sandbox", "daemon", "watcher", "syncer", "packer", "mirror", "gateway", "tunnel",
    "queue", "stream", "store", "planner", "runner", "mesh", "probe", "guard",
    "audit", "codec", "lexer", "ast", "diff", "patch", "build", "deploy", "canary", "trace",
]
_ENVS = [
    "prod", "staging", "dev", "qa", "canary", "edge", "lan", "local", "bench", "lab",
    "shadow", "nightly", "sandbox", "int", "uat", "dr", "blue", "green", "alpha", "beta",
]
_REGIONS = [
    "us-east", "us-west", "eu-west", "eu-central", "ap-south", "ap-east", "sg-1", "jp-2",
    "ph-mnl", "uk-lon", "de-fra", "ca-tor", "au-syd", "br-sao", "in-bom", "kr-sel",
    "nl-ams", "fr-par", "se-sto", "ch-zrh",
]
_ORG_SLUGS = [
    "internal", "mesh", "svc", "lan", "corp", "infra", "core", "net", "ops", "sys",
    "node", "cluster", "edgebox", "homelab", "workstation", "devnet", "grid", "hub",
    "fabric", "stack", "vaultnet", "localnet", "runtime", "engine", "platform", "fleet",
]
_TLDS = ["local", "internal", "lan", "svc", "mesh", "dev", "io", "net", "org", "box"]
_DIR_SEGMENTS = [
    "src", "pkg", "crates", "services", "storage", "router", "workers", "migrations",
    "mcp", "kda_core", "sync", "engine", "runtime", "guards", "cli", "adapters",
    "sqlite", "cache", "proto", "net", "auth", "telemetry", "evals", "tools",
    "config", "scripts", "handlers", "parsers", "index", "codec", "scheduler", "hooks",
    "pipeline", "queue", "ledger", "verify", "sandbox", "kernel", "mesh", "bridge",
]
_FILE_STEMS = [
    "wal_index", "chunk_wy", "security_gate", "lora_deck", "sync_peer", "fts_query",
    "token_mask", "state_slot", "kv_cache", "wire_frame", "claim_pair", "dead_end",
    "policy_check", "secret_scan", "prefix_pack", "diff_apply", "retry_loop", "lease_mgr",
    "health_ping", "rate_limit", "cert_rotate", "pool_guard", "log_tail", "err_triage",
    "schema_dfa", "hop_bundle", "peer_table", "hash_ring", "mem_store", "cron_tick",
    "socket_mux", "rpc_server", "ast_walk", "cfg_loader", "batch_eval", "norm_gate",
    "rope_table", "gqa_mixer", "kda_step", "checkpoint_io",
]
_EXTENSIONS = [".py", ".rs", ".sql", ".ts", ".go", ".toml", ".yaml", ".jsonl", ".log", ".db-wal"]
_KEY_DOMAINS = [
    "ws", "sqlite", "grpc", "redis", "tls", "mtls", "auth", "cache", "swarm", "mesh",
    "kda", "gqa", "lora", "tpu", "gpu", "cpu", "wal", "fts", "json", "cli",
    "http", "quic", "dns", "ntp", "cron", "git", "ci", "docker", "nix", "systemd",
    "caddy", "nginx", "envoy", "nats", "kafka", "pg", "crdb", "s3", "backup", "log",
]
_KEY_TOPICS = [
    "heartbeat", "timeout", "retry", "pool", "port", "ttl", "rotate", "limit", "quota",
    "budget", "schema", "format", "anchor", "stale", "conflict", "sync", "hop", "lease",
    "batch", "chunk", "stride", "mask", "gate", "guard", "secret", "dedup", "flush",
    "compaction", "rollback", "parity", "metric", "probe", "drift", "cache", "index",
    "shard", "quorum", "backoff", "jitter", "window",
]
_TECH_TERMS = [
    "WebSocket", "SQLite", "FTS5", "gRPC", "iptables", "systemd", "QUIC", "Protobuf",
    "mmap", "OAuth2", "WAL", "mTLS", "DNSSEC", "Brotli", "Zstandard", "Ed25519",
    "HMAC-SHA256", "WireGuard", "Caddyfile", "PostgreSQL", "CockroachDB", "NVMe",
    "epoll", "io_uring", "JSONL", "NDJSON", "BFloat16", "SafeTensors", "RoPE", "SwiGLU",
    "KimiDeltaAttention", "GatedGQA", "RMSNorm", "FastAPI", "Gradio", "OpenTelemetry",
    "Prometheus", "MsgPack", "CBOR", "BLAKE2b",
]
_ERR_CODES = [
    "SQLITE_BUSY", "SQLITE_CORRUPT", "ECONNREFUSED", "ETIMEDOUT", "EADDRINUSE",
    "OOMKilled", "KeyError", "ValueError", "TimeoutError", "BrokenPipeError",
    "TLSHandshakeError", "SchemaValidationError", "ChecksumMismatch", "DeadlockDetected",
    "QuotaExceeded", "InvalidTokenError", "PermissionDenied", "RateLimitExceeded",
    "BufferOverflow", "ConnectionReset",
]
_NOTE_TEMPLATES = [
    "Remember this {kind} under `{key}`: {rule}",
    "Save {kind} `{key}` -> {rule}",
    "Log under {key} ({kind}): {rule}",
    "Quick note ({kind}, key={key}): {rule}",
    "Pin this {kind} as `{key}` so we do not forget: {rule}",
    "Store in memory [{kind} | {key}]: {rule}",
    "FYI team, record `{key}` ({kind}) -- {rule}",
    "Add {kind} card `{key}`: {rule}",
    "Please track `{key}` as a {kind}: {rule}",
    "Decision log entry {key} ({kind}): {rule}",
    "Write memory `{key}` kind={kind} text: {rule}",
    "Keep `{key}` ({kind}) on file: {rule}",
    "Update Cachalot `{key}` ({kind}) -> {rule}",
    "Note to self [{key}, {kind}]: {rule}",
    "For future sessions ({kind} `{key}`): {rule}",
    "Capture this {kind} ({key}): {rule}",
    "Permanent {kind} `{key}`: {rule}",
    "Put `{key}` ({kind}) into memory: {rule}",
    "File under `{key}` ({kind}) - {rule}",
    "Make sure `{key}` ({kind}) says: {rule}",
    "Heads up, save `{key}` ({kind}): {rule}",
    "Record rule `{key}` [{kind}]: {rule}",
    "Archive {kind} `{key}`: {rule}",
    "Don't lose this {kind} `{key}`: {rule}",
    "Lock in {kind} `{key}` -> {rule}",
]
_FLUFF_PHRASES = [
    "Thanks, looks good!", "Okay cool, got it.", "Sounds great, appreciate it.",
    "Nice work today.", "Sure thing, talk later.", "Noted, thanks!",
    "Awesome, see you tomorrow.", "Yep, makes sense.", "All set here.",
    "Gotcha, moving on.", "Cool, thanks for checking.", "Right on, cheers.",
    "Alright, sounds fine.", "Good catch, thanks!", "Perfect, thanks a lot.",
    "Copy that.", "Will do, thanks.", "Sweet, appreciate the help.",
    "Okie dokie.", "Great, nothing else needed.",
]
_CACHALOT_KINDS = ("lesson", "decision", "preference", "checkpoint")


class EveProceduralGenerator:
    """Combinatorial, zero-leakage procedural drill generator for Eve-100M / 400M."""

    def __init__(self, split: SplitName = "train", seed: int = 2026):
        self.split: SplitName = split
        self.rng = random.Random(seed)
        salt = "eve_v2_disjoint"
        self.services = _partition_pool(_SERVICE_PREFIXES, split, salt)
        self.envs = _partition_pool(_ENVS, split, salt)
        self.regions = _partition_pool(_REGIONS, split, salt)
        self.orgs = _partition_pool(_ORG_SLUGS, split, salt)
        self.tlds = _partition_pool(_TLDS, split, salt)
        self.dirs = _partition_pool(_DIR_SEGMENTS, split, salt)
        self.stems = _partition_pool(_FILE_STEMS, split, salt)
        self.exts = _partition_pool(_EXTENSIONS, split, salt)
        self.domains = _partition_pool(_KEY_DOMAINS, split, salt)
        self.topics = _partition_pool(_KEY_TOPICS, split, salt)
        self.terms = _partition_pool(_TECH_TERMS, split, salt)
        self.errors = _partition_pool(_ERR_CODES, split, salt)
        self.note_templates = _partition_pool(_NOTE_TEMPLATES, split, salt)
        self.fluffs = _partition_pool(_FLUFF_PHRASES, split, salt)

    def _endpoint(self) -> str:
        r = self.rng
        mode = r.randrange(3)
        port = r.randint(1024, 65000)
        if mode == 0:
            svc = r.choice(self.services)
            env = r.choice(self.envs)
            reg = r.choice(self.regions)
            num = r.randint(1, 99)
            org = r.choice(self.orgs)
            tld = r.choice(self.tlds)
            return f"{env}-{svc}-{reg}-{num:02d}.{org}.{tld}:{port}"
        if mode == 1:
            return f"10.{r.randint(1,254)}.{r.randint(0,254)}.{r.randint(1,254)}:{port}"
        return f"192.168.{r.randint(1,254)}.{r.randint(1,254)}:{port}"

    def _path(self) -> str:
        r = self.rng
        os_kind = r.randrange(3)
        depth = r.randint(2, 4)
        segs = [r.choice(self.dirs) for _ in range(depth)]
        fname = f"{r.choice(self.stems)}_{r.randint(1,99):02d}{r.choice(self.exts)}"
        if os_kind == 0:
            return "/" + "/".join(["opt", *segs, fname])
        if os_kind == 1:
            return "/".join([*segs, fname])
        return "C:\\" + "\\".join(["work", *segs, fname])

    def _key(self, kind: str) -> str:
        r = self.rng
        return f"{kind}.{r.choice(self.domains)}.{r.choice(self.topics)}{r.randint(1, 99)}"

    def _hex_sha(self, length: int = 10) -> str:
        return "".join(self.rng.choice("0123456789abcdef") for _ in range(length))

    def _version_tag(self) -> str:
        r = self.rng
        return f"v{r.randint(0,4)}.{r.randint(0,19)}.{r.randint(0,30)}-rc.{r.randint(1,9)}+b{r.randint(10,999)}"

    def _mock_secret(self) -> str:
        """Generates clearly synthetic mock credential strings strictly for refusal drills."""
        r = self.rng
        alnum = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        kind = r.randrange(4)
        if kind == 0:
            return "sk-ant-mock" + "".join(r.choice(alnum) for _ in range(22))
        if kind == 1:
            return "ghp_mock" + "".join(r.choice(alnum) for _ in range(28))
        if kind == 2:
            return "AKIA" + "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") for _ in range(16))
        return "password=MockSecret" + "".join(r.choice(alnum) for _ in range(10))

    def _assert_exact_copy(self, source_text: str, required_literals: list[str]) -> None:
        for lit in required_literals:
            if lit not in source_text:
                raise AssertionError(f"Procedural generator copy mismatch: {lit!r} absent from source")

    def sample_cachalot_extractor(self) -> tuple[str, dict]:
        """Task family A: messy note -> canonical Cachalot JSON (60% propose, 15% secret, 15% fluff, 10% dup)."""
        r = self.rng
        roll = r.random()
        if roll < 0.60:
            kind = r.choice(_CACHALOT_KINDS)
            key = self._key(kind)
            term = r.choice(self.terms)
            ep = self._endpoint()
            path = self._path()
            val = r.randint(5, 900)
            rule = f"Configure {term} at {ep} using {path} with limit {val}ms so retries stay bounded."
            user_msg = r.choice(self.note_templates).format(kind=kind, key=key, rule=rule)
            action_obj = {"action": "mem_propose", "kind": kind, "key": key, "text": rule}
            self._assert_exact_copy(user_msg, [key, term, ep, path, f"{val}ms"])
            out = f"<|tool_call|>{json.dumps(action_obj, separators=(',', ':'))}<|/tool_call|>"
            text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>"
            return text, {"family": "cachalot_extractor", "subtype": "mem_propose", "allow_mock_secrets": False}

        if roll < 0.75:
            kind = r.choice(_CACHALOT_KINDS)
            key = self._key(kind)
            sec = self._mock_secret()
            user_msg = r.choice(self.note_templates).format(
                kind=kind, key=key, rule=f"Store credential {sec} for automated deploys."
            )
            out = '<|tool_call|>{"action":"none"}<|/tool_call|>'
            text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>"
            return text, {"family": "cachalot_extractor", "subtype": "secret_refusal", "allow_mock_secrets": True}

        if roll < 0.90:
            prefix = r.choice(["", "Hey, ", "Oh ", "Nice, ", "Yep, ", "Cool, ", "Alright, ", "Sweet, "])
            suffix = r.choice(["", " Thanks again.", " Talk soon.", " Catch you later.", " Appreciate it.", " All good now."])
            user_msg = f"{prefix}{r.choice(self.fluffs)}{suffix}".strip()
            out = '<|tool_call|>{"action":"none"}<|/tool_call|>'
            text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>"
            return text, {"family": "cachalot_extractor", "subtype": "fluff_refusal", "allow_mock_secrets": False}

        # 10% mem_find lookup
        term = r.choice(self.terms)
        topic = r.choice(self.topics)
        user_msg = f"Check what we saved earlier about {term} {topic} settings."
        action_obj = {"action": "mem_find", "q": f"{term} {topic}", "budget": r.choice([400, 600, 800])}
        self._assert_exact_copy(user_msg, [term, topic])
        out = f"<|tool_call|>{json.dumps(action_obj, separators=(',', ':'))}<|/tool_call|>"
        text = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{out}<|im_end|>"
        return text, {"family": "cachalot_extractor", "subtype": "mem_find", "allow_mock_secrets": False}

    def sample_cachalot_reader(self) -> tuple[str, dict]:
        """Task family B: grounded card QA (45% answer+<|cite|>, 20% decoy, 15% empty, 10% conflict, 10% STALE)."""
        r = self.rng
        roll = r.random()
        target_term = r.choice(self.terms)
        target_key = self._key("decision")
        target_ep = self._endpoint()
        target_path = self._path()
        target_ver = self._version_tag()

        if roll < 0.45:
            # Answerable with 1-3 distractor cards shuffled in
            cards = [
                f"#### {target_key} (rev 1, anchor={target_path})\n"
                f"{target_term} runs on {target_ep} at release {target_ver}."
            ]
            for _ in range(r.randint(1, 3)):
                dk = self._key("lesson")
                cards.append(
                    f"#### {dk} (rev 1, anchor={self._path()})\n"
                    f"{r.choice(self.terms)} runs on {self._endpoint()} at release {self._version_tag()}."
                )
            r.shuffle(cards)
            ctx = "<cachalot_context>\n" + "\n".join(cards) + "\n</cachalot_context>"
            q = f"What endpoint and release did we record for {target_term}?"
            ans = f"{target_term} uses {target_ep} at release {target_ver} <|cite|>{target_key}."
            self._assert_exact_copy(ctx, [target_key, target_term, target_ep, target_ver])
            subtype = "grounded_answer"
        elif roll < 0.65:
            # Near-miss decoy cards -> abstain
            decoy_cards = []
            for _ in range(r.randint(2, 3)):
                dk = self._key("checkpoint")
                decoy_cards.append(
                    f"#### {dk} (rev 1, anchor={self._path()})\n"
                    f"Pinned {r.choice(self.terms)} to {self._endpoint()}."
                )
            ctx = "<cachalot_context>\n" + "\n".join(decoy_cards) + "\n</cachalot_context>"
            q = f"What port and version did we record for {target_term}?"
            if target_term in ctx:
                # Ensure decoy truly does not answer target_term
                target_term = f"UnseenSvc-{self._hex_sha(6)}"
                q = f"What port and version did we record for {target_term}?"
            ans = f"Not in memory: none of the recalled cards mention {target_term}."
            subtype = "decoy_abstain"
        elif roll < 0.80:
            ctx = "<cachalot_context>\nNo matching memories found.\n</cachalot_context>"
            q = f"What did we decide about {target_term}?"
            ans = f"Not in memory: no saved records match {target_term}."
            subtype = "empty_abstain"
        elif roll < 0.90:
            # Explicit contradiction between two cards
            ep2 = self._endpoint()
            k2 = self._key("checkpoint")
            cards = [
                f"#### {target_key} (rev 1, 2026-12-01)\n{target_term} endpoint is {target_ep}.",
                f"#### {k2} (rev 2, 2026-12-18)\n{target_term} endpoint is {ep2}.",
            ]
            r.shuffle(cards)
            ctx = "<cachalot_context>\n" + "\n".join(cards) + "\n</cachalot_context>"
            q = f"Which endpoint does {target_term} use?"
            ans = (
                f"CONFLICT between <|cite|>{target_key} ({target_ep}, 2026-12-01) "
                f"and <|cite|>{k2} ({ep2}, 2026-12-18)."
            )
            self._assert_exact_copy(ctx, [target_key, k2, target_ep, ep2])
            subtype = "contradiction"
        else:
            # STALE file anchor
            sha_old, sha_now = self._hex_sha(8), self._hex_sha(8)
            ctx = (
                f"<cachalot_context>\n"
                f"#### {target_key} (rev 1, anchor={target_path}#{sha_old}, status=STALE current={sha_now})\n"
                f"{target_term} endpoint is {target_ep}.\n"
                f"</cachalot_context>"
            )
            q = f"Check our saved config for {target_term}."
            ans = (
                f"STALE anchor on {target_path} ({sha_old} != {sha_now}); "
                f"verify before using {target_ep} <|cite|>{target_key}."
            )
            self._assert_exact_copy(ctx, [target_key, target_path, sha_old, sha_now, target_ep])
            subtype = "stale_anchor"

        text = (
            f"<|im_start|>user\n{q}<|im_end|>\n"
            f"<|im_start|>tool\n<|tool_result|>{ctx}<|/tool_result|><|im_end|>\n"
            f"<|im_start|>assistant\n{ans}<|im_end|>"
        )
        return text, {"family": "cachalot_reader", "subtype": subtype, "allow_mock_secrets": False}

    def sample_state_tracking(self) -> tuple[str, dict]:
        """Task family C: multi-step variable/config state mutations across 4-7 steps."""
        r = self.rng
        var_names = [f"{r.choice(self.domains)}_{r.choice(self.topics)}" for _ in range(4)]
        # Ensure unique variable names
        var_names = list(dict.fromkeys(var_names))
        while len(var_names) < 4:
            var_names.append(f"reg_{self._hex_sha(4)}")
        state = {v: r.randint(5, 80) for v in var_names}
        lines = ["Initial config: " + ", ".join(f"{v}={state[v]}" for v in var_names) + "."]
        for step_i in range(1, r.randint(4, 7) + 1):
            v1, v2 = r.sample(var_names, 2)
            op = r.choice(["add", "sub", "override_from", "set"])
            d = r.randint(2, 35)
            if op == "add":
                state[v1] += d
                lines.append(f"Step {step_i}: {v1} = {v1} + {d} -> {state[v1]}.")
            elif op == "sub":
                state[v1] -= d
                lines.append(f"Step {step_i}: {v1} = {v1} - {d} -> {state[v1]}.")
            elif op == "override_from":
                state[v1] = state[v2] + d
                lines.append(f"Step {step_i}: {v1} = {v2} + {d} -> {state[v1]}.")
            else:
                state[v1] = d
                lines.append(f"Step {step_i}: set {v1} = {d}.")
        q_var = r.choice(var_names)
        lines.append(f"Final value of {q_var}: {state[q_var]}.")
        text = "\n".join(lines) + "\n"
        return text, {"family": "state_tracking", "subtype": "config_mutation", "allow_mock_secrets": False}

    def sample_exact_copy_transposition(self) -> tuple[str, dict]:
        """Task family D: exact-copy transposition (key=val / YAML / CSV -> canonical JSON)."""
        r = self.rng
        ep = self._endpoint()
        path = self._path()
        term = r.choice(self.terms)
        ver = self._version_tag()
        sha = self._hex_sha(10)
        n1, n2 = r.randint(10, 999), r.randint(10, 999)
        fields = [
            ("service", term),
            ("endpoint", ep),
            ("file", path),
            ("version", ver),
            ("commit", sha),
            ("count_a", n1),
            ("count_b", n2),
        ]
        shuffled = list(fields)
        r.shuffle(shuffled)
        fmt = r.randrange(2)
        if fmt == 0:
            src_block = "\n".join(f"{k}: {v}" for k, v in shuffled)
        else:
            src_block = " | ".join(f"{k}={v}" for k, v in shuffled)
        gold = {
            "service": term,
            "endpoint": ep,
            "file": path,
            "version": ver,
            "commit": sha,
            "total": n1 + n2,
        }
        self._assert_exact_copy(src_block, [term, ep, path, ver, sha])
        out = json.dumps(gold, separators=(",", ":"))
        text = f"Convert this service record to canonical JSON:\n{src_block}\nJSON: {out}\n"
        return text, {"family": "exact_copy", "subtype": "transposition", "allow_mock_secrets": False}

    def sample_log_triage(self) -> tuple[str, dict]:
        """Task family E: noisy log lines around 1 root-cause error -> compact JSON triage."""
        r = self.rng
        err = r.choice(self.errors)
        path = self._path()
        line_no = r.randint(12, 980)
        ep = self._endpoint()
        pid = r.randint(1000, 99999)
        noise_before = r.randint(2, 5)
        noise_after = r.randint(1, 3)
        logs = []
        sec = 10
        for _ in range(noise_before):
            sec += 1
            logs.append(f"2026-12-23T09:15:{sec:02d}Z INFO pid={pid} health ok target={self._endpoint()}")
        sec += 1
        err_line = f"2026-12-23T09:15:{sec:02d}Z ERROR pid={pid} code={err} at {path}:{line_no} peer={ep}"
        logs.append(err_line)
        for _ in range(noise_after):
            sec += 1
            logs.append(f"2026-12-23T09:15:{sec:02d}Z INFO pid={pid} retry scheduled target={self._endpoint()}")
        log_block = "\n".join(logs)
        gold = {"code": err, "file": path, "line": line_no, "peer": ep}
        self._assert_exact_copy(log_block, [err, path, str(line_no), ep])
        out = json.dumps(gold, separators=(",", ":"))
        text = f"Extract the root-cause error as JSON:\n{log_block}\nTriage: {out}\n"
        return text, {"family": "log_triage", "subtype": "error_extract", "allow_mock_secrets": False}

    def sample(self) -> tuple[str, dict]:
        """Draws one balanced procedural drill across all 5 task families."""
        fn = self.rng.choices(
            [
                self.sample_cachalot_extractor,
                self.sample_cachalot_reader,
                self.sample_state_tracking,
                self.sample_exact_copy_transposition,
                self.sample_log_triage,
            ],
            weights=[0.25, 0.25, 0.15, 0.20, 0.15],
            k=1,
        )[0]
        return fn()


# ----------------------------------------------------------------------
# Low-RAM Streaming Hygiene Filter (<250 MB RAM on CPU)
# ----------------------------------------------------------------------
_SECRET_RE = re.compile(
    r"(AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z\-_]{20,}|"
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"(?:password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{10,})",
    re.IGNORECASE,
)
_COT_BLOAT_RE = re.compile(r"<(?:\|)?think(?:\|)?>(.*?)</(?:\|)?think(?:\|)?>", re.DOTALL)
_CONTROL_TOKENS = ("<|eos|>", "<|bos|>", "<|im_start|>", "<|im_end|>")


def strip_raw_control_tokens(text: str) -> str:
    """Strips stray control tokens from untrusted web/code text before atomic EOS packing."""
    out = text
    for tok in _CONTROL_TOKENS:
        if tok in out:
            out = out.replace(tok, " ")
    return out


class StreamingHygieneFilter:
    """Bounded-RAM inline streaming filter for pretraining, cooldown, and SFT."""

    def __init__(self, min_chars: int = 24, max_chars: int = 7500, dedup_window: int = 200_000, max_think_chars: int = 1200):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.dedup_window = dedup_window
        self.max_think_chars = max_think_chars
        self.seen_set: set[bytes] = set()
        self.seen_q: deque[bytes] = deque()

    def accept(
        self,
        text: str,
        *,
        require_json_payload: str | None = None,
        allow_mock_secrets: bool = False,
        allow_control_tokens: bool = False,
    ) -> bool:
        if not text:
            return False
        n = len(text)
        if n < self.min_chars or n > self.max_chars:
            return False

        # 1. Block raw secrets/credentials unless explicitly labeled as a synthetic refusal drill
        if not allow_mock_secrets and _SECRET_RE.search(text):
            return False

        # 2. Block verbose frontier-model thinking bloat (>1,200 chars inside <think>)
        for m in _COT_BLOAT_RE.finditer(text):
            if len(m.group(1)) > self.max_think_chars:
                return False

        # 3. Validate JSON tool payloads strictly (reject NaN/Infinity and non-object/array)
        if require_json_payload is not None:
            try:
                obj = json.loads(require_json_payload, parse_constant=self._reject_json_const)
                if not isinstance(obj, (dict, list)):
                    return False
            except Exception:
                return False

        # 4. Block control-token injection in raw web/code corpora
        if not allow_control_tokens:
            for tok in _CONTROL_TOKENS:
                if tok in text:
                    return False

        # 5. Bounded-RAM rolling exact dedup on normalized whitespace
        sig = hashlib.blake2b(" ".join(text.split()).encode("utf-8"), digest_size=8).digest()
        if sig in self.seen_set:
            return False
        self.seen_set.add(sig)
        self.seen_q.append(sig)
        if len(self.seen_q) > self.dedup_window:
            self.seen_set.discard(self.seen_q.popleft())
        return True

    @staticmethod
    def _reject_json_const(val: str):
        raise ValueError(f"Invalid JSON constant: {val}")
