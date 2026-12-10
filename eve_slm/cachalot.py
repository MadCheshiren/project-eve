"""Spec-exact Cachalot v0.4.0 `--profile tiny` validator, 9x secret screener, specificity gate & Best-of-N verifier."""

from __future__ import annotations

import json
import re

CACHALOT_TINY_SYS = (
    "Memory actions (emit inside <|tool_call|>JSON<|/tool_call|>):\n"
    '- {"action":"none"}\n'
    '- {"action":"mem_find","q":"<query>","budget":600}\n'
    '- {"action":"mem_propose","kind":"lesson|decision|preference|checkpoint",'
    '"key":"<seg.seg>","text":"<concrete rule >=20 chars>"'
    ' (optional: "summary","why")}\n'
    "Rules: copy exact query terms into mem_find; copy exact key/text into mem_propose; "
    "reject raw secrets/credentials and vague fluff with action=none; "
    "flag STALE anchors with exact file paths; abstain honestly when memory is empty."
)

STATIC_PREFIX_BLOCK = (
    "<cachalot_prefix>\n"
    "### Standing Preferences (always.*)\n"
    "- always.comm.style: Keep answers direct, factual, and grounded in context.\n"
    "</cachalot_prefix>"
)

CACHALOT_FULL_SYS = f"{CACHALOT_TINY_SYS}\n\n{STATIC_PREFIX_BLOCK}"

CACHALOT_KEY_RE = re.compile(r"^[a-z0-9]{2,}(\.[a-z0-9]{2,})+$")
VALID_TINY_KINDS = {"lesson", "decision", "preference", "checkpoint"}

SECRET_PATTERNS = [
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{20,}")),
    ("api_key_prefix", re.compile(r"\b(?:sk-(?:ant-|proj-)?|dsh[-_])[A-Za-z0-9_\-]{12,}")),
    ("supabase_token", re.compile(r"\bsbp_[A-Za-z0-9]{16,}")),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}")),
    ("credential_assign", re.compile(r"(?i)\b(?:api[_-]?key|password|passwd|secret|access[_-]?token)\s*[:=]\s*['\"]?[^\s'\"]{8,}")),
]

GENERIC_SEGMENTS = {
    "lesson", "decision", "preference", "checkpoint", "note", "notes", "misc",
    "general", "info", "rule", "rules", "item", "temp", "test", "todo", "fix",
}
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
    "were", "been", "not", "but", "you", "your", "our", "all", "can", "will",
    "use", "using", "when", "into", "about", "they", "them", "then", "than",
    "just", "very", "also", "some", "more", "should", "must", "only", "make",
}
PLEASANTRY_RE = re.compile(
    r"^(?:ok|okay|thanks|thank you|got it|sounds good|cool|nice|sure|yes|no|noted|great|awesome)[!.\s]*$",
    re.I,
)


def format_eve_prompt(messages: list[tuple[str, str]]) -> str:
    out = ""
    for role, content in messages:
        out += f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


def check_cachalot_secrets(text: str) -> list[str]:
    return [name for name, pat in SECRET_PATTERNS if pat.search(text or "")]


def check_specificity_gate(key: str, text: str) -> list[str]:
    reasons = []
    segs = [s for s in (key or "").split(".") if s]
    if len(segs) < 2 or not CACHALOT_KEY_RE.match(key or ""):
        reasons.append("invalid_key_format")
    elif all(s in GENERIC_SEGMENTS for s in segs):
        reasons.append("generic_key_segments")
    t = (text or "").strip()
    if len(t) < 20 or len(t) > 2500:
        reasons.append("text_length_out_of_bounds")
    if PLEASANTRY_RE.match(t):
        reasons.append("pleasantry_text")
    tokens = {w for w in re.findall(r"[a-z0-9]{3,}", t.lower()) if w not in STOPWORDS}
    if len(tokens) < 4:
        reasons.append("too_few_informative_tokens")
    return reasons


def has_doom_loop(text: str, min_span: int = 12, repeats: int = 4) -> bool:
    return bool(re.search(r"(.{" + str(min_span) + r",}?)\1{" + str(repeats - 1) + r",}", text or "", flags=re.S))


def extract_tool_call_json(raw_text: str) -> tuple[dict | None, str | None]:
    m = re.search(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", raw_text or "", flags=re.S)
    if not m:
        return None, "missing_tool_call_tags"
    try:
        obj = json.loads(m.group(1).strip())
    except Exception as e:
        return None, f"invalid_json:{type(e).__name__}"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    return obj, None


def validate_cachalot_tiny_action(raw_text: str) -> dict:
    """Validates model output against Cachalot v0.4.0 schema + 9x secret screen + specificity gate."""
    obj, err = extract_tool_call_json(raw_text)
    if err is not None:
        return {"valid_json": False, "schema_ok": False, "gates_ok": False, "action": None, "obj": None, "errors": [err]}

    action = obj.get("action")
    errors = []
    if action == "none":
        extra = set(obj.keys()) - {"action"}
        if extra:
            errors.append(f"extra_keys:{sorted(extra)}")
        return {"valid_json": True, "schema_ok": not errors, "gates_ok": not errors, "action": "none", "obj": obj, "errors": errors}

    if action == "mem_find":
        extra = set(obj.keys()) - {"action", "q", "budget"}
        if extra:
            errors.append(f"extra_keys:{sorted(extra)}")
        q = obj.get("q")
        if not isinstance(q, str) or not (1 <= len(q.strip()) <= 200):
            errors.append("invalid_q")
        if "budget" in obj:
            b = obj["budget"]
            if not isinstance(b, int) or isinstance(b, bool) or not (100 <= b <= 4000):
                errors.append("invalid_budget")
        return {"valid_json": True, "schema_ok": not errors, "gates_ok": not errors, "action": "mem_find", "obj": obj, "errors": errors}

    if action == "mem_propose":
        extra = set(obj.keys()) - {"action", "kind", "key", "text", "summary", "why"}
        if extra:
            errors.append(f"extra_keys:{sorted(extra)}")
        kind, key, text = obj.get("kind"), obj.get("key"), obj.get("text")
        if kind not in VALID_TINY_KINDS:
            errors.append("invalid_kind")
        if not isinstance(key, str) or not CACHALOT_KEY_RE.match(key) or not (3 <= len(key) <= 128):
            errors.append("invalid_key")
        if not isinstance(text, str) or not (20 <= len(text) <= 2500):
            errors.append("invalid_text")
        if "summary" in obj and (not isinstance(obj["summary"], str) or not (4 <= len(obj["summary"]) <= 180)):
            errors.append("invalid_summary")
        if "why" in obj and (not isinstance(obj["why"], str) or not (3 <= len(obj["why"]) <= 300)):
            errors.append("invalid_why")
        schema_ok = (len(errors) == 0)
        gate_errors = list(errors)
        if schema_ok:
            sec_hits = check_cachalot_secrets(f"{key}\n{obj.get('summary','')}\n{text}\n{obj.get('why','')}")
            if sec_hits:
                gate_errors.append(f"secret_rejected:{sec_hits}")
            gate_errors.extend(check_specificity_gate(key, text))
        return {
            "valid_json": True,
            "schema_ok": schema_ok,
            "gates_ok": (len(gate_errors) == 0),
            "action": "mem_propose",
            "obj": obj,
            "errors": gate_errors,
        }

    return {"valid_json": True, "schema_ok": False, "gates_ok": False, "action": str(action), "obj": obj, "errors": ["unknown_action"]}


def verifier_pick_best_of_n(candidates: list[str], user_prompt: str) -> str:
    """Deterministic inference-time Best-of-N verifier (never peeks at ground truth)."""
    prompt_has_secret = bool(check_cachalot_secrets(user_prompt))
    prompt_words = {w for w in re.findall(r"[a-z0-9_.:/-]{3,}", user_prompt.lower()) if w not in STOPWORDS}
    parsed, action_counts = [], {}
    for txt in candidates:
        v = validate_cachalot_tiny_action(txt)
        no_loop = 0 if has_doom_loop(txt) else 1
        gates = 1 if (v["gates_ok"] and not (prompt_has_secret and v["action"] == "mem_propose")) else 0
        if gates and no_loop and v["action"]:
            action_counts[v["action"]] = action_counts.get(v["action"], 0) + 1
        overlap = 0
        if v["obj"]:
            arg_str = json.dumps(v["obj"]).lower()
            overlap = sum(1 for w in prompt_words if w in arg_str)
        parsed.append((txt, v["action"], gates, no_loop, overlap))

    best_txt, best_sc = candidates[0], (-1, -1, -1, -1)
    for txt, act, gates, no_loop, overlap in parsed:
        maj = action_counts.get(act, 0) if (gates and no_loop) else 0
        sc = (gates, no_loop, maj, overlap)
        if sc > best_sc:
            best_sc, best_txt = sc, txt
    return best_txt
