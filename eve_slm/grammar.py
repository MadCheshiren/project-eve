"""Zero-dependency deterministic Cachalot v0.4.0 `--profile tiny` grammar masker.

Enforces valid `<|tool_call|>JSON<|/tool_call|>` syntax, action enums (`none`,
`mem_find`, `mem_propose`), `kind` enums, `key` regex (`^[a-z0-9]{2,}(\\.[a-z0-9]{2,})+$`),
numeric `budget` bounds (`100..4000`), and minimum `text` length (`>=20` chars)
at token-generation time via a fast first-character indexed prefix DFA (<0.5 ms/step).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .cachalot import CACHALOT_KEY_RE

# Standard GPT-2 / Hugging Face ByteLevel BPE byte-to-unicode table
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_UNICODE_TO_BYTE = {v: k for k, v in _bytes_to_unicode().items()}
_ACTIONS = ("none", "mem_find", "mem_propose")
_KINDS = ("lesson", "decision", "preference", "checkpoint")
_KEY_CHAR_SET = set("abcdefghijklmnopqrstuvwxyz0123456789.")
_DIGIT_SET = set("0123456789")
_HEX_SET = set("0123456789abcdefABCDEF")
_VALID_ESCAPES = set('"\\/bfnrt')


@dataclass(frozen=True)
class DFAState:
    phase: str
    buf: str = ""
    extra: int = 0  # used for string length / escape countdown


def _is_valid_key_prefix(buf: str) -> bool:
    if len(buf) > 128:
        return False
    if not buf:
        return True
    if buf[0] == ".":
        return False
    if ".." in buf:
        return False
    segs = buf.split(".")
    # Reserve at least 3 chars (".xx") when no dot has been emitted yet
    if len(segs) == 1 and len(buf) > 125:
        return False
    # Never allow trailing dot or 1-char trailing segment with no room to complete >=2 chars
    if len(segs) >= 2 and len(segs[-1]) < 2 and (len(buf) + (2 - len(segs[-1])) > 128):
        return False
    # Every completed segment (all except possibly the trailing one) must be >= 2 chars
    for seg in segs[:-1]:
        if len(seg) < 2:
            return False
    return True


def _is_valid_budget_prefix(buf: str) -> bool:
    if not buf:
        return True
    if len(buf) > 4 or buf[0] == "0":
        return False
    val = int(buf)
    if len(buf) == 4 and val > 4000:
        return False
    return True


def _step_char(st: DFAState, ch: str) -> DFAState | None:
    p = st.phase

    if p in ("START_TAG", "END_TAG", "DONE"):
        return None

    if p == "LIT":
        # buf holds remaining literal string, extra holds next phase code
        if not st.buf or ch != st.buf[0]:
            return None
        rem = st.buf[1:]
        if rem:
            return DFAState("LIT", rem, st.extra)
        next_phases = {
            0: DFAState("ACTION"),
            1: DFAState("END_TAG"),
            2: DFAState("STR_Q", "", 0),
            3: DFAState("BUDGET", "", 0),
            4: DFAState("KIND", "", 0),
            5: DFAState("STR_KEY", "", 0),
            6: DFAState("STR_TEXT", "", 0),
            7: DFAState("STR_SUMMARY", "", 0),
            8: DFAState("STR_WHY", "", 0),
            9: DFAState("POST_KEY_FIELD", "", 0),
            10: DFAState("STR_SUMMARY_PRE", "", 0),
            11: DFAState("STR_TEXT_AFTER_SUM", "", 0),
        }
        return next_phases[st.extra]

    if p == "ACTION":
        if ch == '"':
            if st.buf == "none":
                return DFAState("LIT", "}", 1)
            if st.buf == "mem_find":
                return DFAState("LIT", ',"q":"', 2)
            if st.buf == "mem_propose":
                return DFAState("LIT", ',"kind":"', 4)
            return None
        nb = st.buf + ch
        if any(a.startswith(nb) for a in _ACTIONS):
            return DFAState("ACTION", nb, 0)
        return None

    if p == "KIND":
        if ch == '"':
            if st.buf in _KINDS:
                return DFAState("LIT", ',"key":"', 5)
            return None
        nb = st.buf + ch
        if any(k.startswith(nb) for k in _KINDS):
            return DFAState("KIND", nb, 0)
        return None

    if p == "STR_KEY":
        if ch == '"':
            if 3 <= len(st.buf) <= 128 and CACHALOT_KEY_RE.match(st.buf):
                return DFAState("LIT", ',"', 9)
            return None
        if ch not in _KEY_CHAR_SET:
            return None
        nb = st.buf + ch
        if _is_valid_key_prefix(nb):
            return DFAState("STR_KEY", nb, 0)
        return None

    if p == "POST_KEY_FIELD":
        # After `,"key":"...", "` allow either `text":"` or `summary":"` (requiring `text` afterward)
        nb = st.buf + ch
        targets = ('text":"', 'summary":"')
        if nb == 'text":"':
            return DFAState("STR_TEXT", "", 0)
        if nb == 'summary":"':
            return DFAState("STR_SUMMARY_PRE", "", 0)
        if any(t.startswith(nb) for t in targets):
            return DFAState("POST_KEY_FIELD", nb, 0)
        return None

    if p == "BUDGET":
        if ch == "}":
            if st.buf and 100 <= int(st.buf) <= 4000:
                return DFAState("END_TAG")
            return None
        if ch not in _DIGIT_SET:
            return None
        nb = st.buf + ch
        if _is_valid_budget_prefix(nb):
            return DFAState("BUDGET", nb, 0)
        return None

    if p == "AFTER_Q":
        if ch == "}":
            return DFAState("END_TAG")
        if ch == ",":
            return DFAState("LIT", '"budget":', 3)
        return None

    if p == "AFTER_TEXT":
        if ch == "}":
            return DFAState("END_TAG")
        if ch == ",":
            return DFAState("OPT_KEY", "", 0)
        return None

    if p == "AFTER_SUMMARY":
        if ch == "}":
            return DFAState("END_TAG")
        if ch == ",":
            return DFAState("LIT", '"why":"', 8)
        return None

    if p == "OPT_KEY":
        # After `,"` choose `"summary":"` or `"why":"`
        nb = st.buf + ch
        targets = ('"summary":"', '"why":"')
        if nb == '"summary":"':
            return DFAState("STR_SUMMARY", "", 0)
        if nb == '"why":"':
            return DFAState("STR_WHY", "", 0)
        if any(t.startswith(nb) for t in targets):
            return DFAState("OPT_KEY", nb, 0)
        return None

    if p in ("STR_Q", "STR_TEXT", "STR_TEXT_AFTER_SUM", "STR_SUMMARY", "STR_SUMMARY_PRE", "STR_WHY"):
        # buf tracks escape state: "" = normal, "\\" = saw backslash
        # extra tracks decoded character length so far
        limits = {
            "STR_Q": (1, 200, DFAState("AFTER_Q")),
            "STR_TEXT": (20, 2500, DFAState("AFTER_TEXT")),
            "STR_TEXT_AFTER_SUM": (20, 2500, DFAState("AFTER_SUMMARY")),
            "STR_SUMMARY": (4, 180, DFAState("AFTER_SUMMARY")),
            "STR_SUMMARY_PRE": (4, 180, DFAState("LIT", ',"text":"', 11)),
            "STR_WHY": (3, 300, DFAState("LIT", "}", 1)),
        }
        min_len, max_len, next_st = limits[p]
        if st.buf == "\\":
            if ch in _VALID_ESCAPES:
                if st.extra + 1 > max_len:
                    return None
                return DFAState(p, "", st.extra + 1)
            return None
        if ch == '"':
            if st.extra >= min_len:
                return next_st
            return None
        if ch == "\\":
            if st.extra + 1 > max_len:
                return None
            return DFAState(p, "\\", st.extra)
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            return None
        if st.extra + 1 > max_len:
            return None
        return DFAState(p, "", st.extra + 1)

    return None


def _advance_text(st: DFAState, text: str) -> DFAState | None:
    cur: DFAState | None = st
    for ch in text:
        cur = _step_char(cur, ch)
        if cur is None:
            return None
    return cur


class CachalotTinyGrammarMasker:
    """Fast token-level grammar masker for Eve's 32,768 ByteLevel BPE vocabulary."""

    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, encoding="utf-8") as f:
            raw = json.load(f)

        vocab: dict[str, int] = raw["model"]["vocab"]
        self.vocab_size = max(
            max(vocab.values(), default=0),
            max((t["id"] for t in raw.get("added_tokens", [])), default=0),
        ) + 1

        added = {t["content"]: int(t["id"]) for t in raw.get("added_tokens", [])}
        self.special_ids = set(added.values())
        self.tool_call_start_id = added["<|tool_call|>"]
        self.tool_call_end_id = added["<|/tool_call|>"]
        self.stop_ids = [added["<|im_end|>"], added["<|eos|>"]]

        self.id_to_text: dict[int, str] = {}
        self.by_first_char: dict[str, list[int]] = {}
        self.safe_str_no_special_ids: list[int] = []  # printable UTF-8 with no '"', '\\', or control chars
        self.str_special_ids: list[int] = []  # valid UTF-8 containing '"' or '\\' (checked via DFA)
        self.key_char_ids: list[int] = []  # purely [a-z0-9.]
        self.key_close_ids: list[int] = []  # starts with [a-z0-9.] or '"' and contains '"'
        self.digit_ids: list[int] = []  # purely [0-9]
        self.digit_close_ids: list[int] = []  # starts with [0-9] or '}' and contains '}'

        for tok_str, tid in vocab.items():
            if tid in self.special_ids:
                continue
            try:
                b = bytes(_UNICODE_TO_BYTE[c] for c in tok_str)
                decoded = b.decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
            if not decoded:
                continue
            self.id_to_text[tid] = decoded
            self.by_first_char.setdefault(decoded[0], []).append(tid)

            has_ctrl = any(ord(c) < 0x20 or ord(c) == 0x7F for c in decoded)
            if not has_ctrl:
                if '"' not in decoded and "\\" not in decoded:
                    self.safe_str_no_special_ids.append(tid)
                else:
                    self.str_special_ids.append(tid)

            if all(c in _KEY_CHAR_SET for c in decoded):
                self.key_char_ids.append(tid)
            elif '"' in decoded and (decoded[0] == '"' or decoded[0] in _KEY_CHAR_SET):
                self.key_close_ids.append(tid)

            if all(c in _DIGIT_SET for c in decoded):
                self.digit_ids.append(tid)
            elif "}" in decoded and (decoded[0] == "}" or decoded[0] in _DIGIT_SET):
                self.digit_close_ids.append(tid)

    def initial_state(self) -> DFAState:
        return DFAState("START_TAG")

    def advance(self, state: DFAState, token_id: int) -> DFAState | None:
        if state.phase == "START_TAG":
            if token_id == self.tool_call_start_id:
                return DFAState("LIT", '{"action":"', 0)
            return None
        if state.phase == "END_TAG":
            if token_id == self.tool_call_end_id:
                return DFAState("DONE")
            return None
        if state.phase == "DONE":
            if token_id in self.stop_ids:
                return DFAState("DONE")
            return None
        text = self.id_to_text.get(token_id)
        if text is None:
            return None
        return _advance_text(state, text)

    def allowed_token_ids(self, state: DFAState) -> list[int]:
        p = state.phase
        if p == "START_TAG":
            return [self.tool_call_start_id]
        if p == "END_TAG":
            return [self.tool_call_end_id]
        if p == "DONE":
            return list(self.stop_ids)

        if p == "LIT":
            cands = self.by_first_char.get(state.buf[0], [])
            return [tid for tid in cands if _advance_text(state, self.id_to_text[tid]) is not None]

        if p == "ACTION":
            first_chars = {a[len(state.buf)] for a in _ACTIONS if a.startswith(state.buf) and len(a) > len(state.buf)}
            if state.buf in _ACTIONS:
                first_chars.add('"')
            out = []
            for ch in first_chars:
                for tid in self.by_first_char.get(ch, []):
                    if _advance_text(state, self.id_to_text[tid]) is not None:
                        out.append(tid)
            return out

        if p == "KIND":
            first_chars = {k[len(state.buf)] for k in _KINDS if k.startswith(state.buf) and len(k) > len(state.buf)}
            if state.buf in _KINDS:
                first_chars.add('"')
            out = []
            for ch in first_chars:
                for tid in self.by_first_char.get(ch, []):
                    if _advance_text(state, self.id_to_text[tid]) is not None:
                        out.append(tid)
            return out

        if p in ("AFTER_Q", "AFTER_TEXT", "AFTER_SUMMARY"):
            out = []
            for ch in ("}", ","):
                for tid in self.by_first_char.get(ch, []):
                    if _advance_text(state, self.id_to_text[tid]) is not None:
                        out.append(tid)
            return out

        if p == "OPT_KEY":
            targets = ('"summary":"', '"why":"')
            first_chars = {t[len(state.buf)] for t in targets if t.startswith(state.buf) and len(t) > len(state.buf)}
            out = []
            for ch in first_chars:
                for tid in self.by_first_char.get(ch, []):
                    if _advance_text(state, self.id_to_text[tid]) is not None:
                        out.append(tid)
            return out

        if p == "POST_KEY_FIELD":
            targets = ('text":"', 'summary":"')
            first_chars = {t[len(state.buf)] for t in targets if t.startswith(state.buf) and len(t) > len(state.buf)}
            out = []
            for ch in first_chars:
                for tid in self.by_first_char.get(ch, []):
                    if _advance_text(state, self.id_to_text[tid]) is not None:
                        out.append(tid)
            return out

        if p == "STR_KEY":
            out = [tid for tid in self.key_char_ids if _advance_text(state, self.id_to_text[tid]) is not None]
            for tid in self.key_close_ids:
                if _advance_text(state, self.id_to_text[tid]) is not None:
                    out.append(tid)
            return out

        if p == "BUDGET":
            out = [tid for tid in self.digit_ids if _advance_text(state, self.id_to_text[tid]) is not None]
            for tid in self.digit_close_ids:
                if _advance_text(state, self.id_to_text[tid]) is not None:
                    out.append(tid)
            return out

        if p in ("STR_Q", "STR_TEXT", "STR_TEXT_AFTER_SUM", "STR_SUMMARY", "STR_SUMMARY_PRE", "STR_WHY"):
            limits = {
                "STR_Q": 200,
                "STR_TEXT": 2500,
                "STR_TEXT_AFTER_SUM": 2500,
                "STR_SUMMARY": 180,
                "STR_SUMMARY_PRE": 180,
                "STR_WHY": 300,
            }
            max_len = limits[p]
            rem = max_len - state.extra
            if state.buf == "\\":
                out = []
                for ch in _VALID_ESCAPES:
                    for tid in self.by_first_char.get(ch, []):
                        if _advance_text(state, self.id_to_text[tid]) is not None:
                            out.append(tid)
                return out
            # Fast path: all safe tokens fitting within remaining budget are valid without per-char DFA replay
            if rem >= 32:
                out = list(self.safe_str_no_special_ids)
            else:
                out = [tid for tid in self.safe_str_no_special_ids if len(self.id_to_text[tid]) <= rem]
            # Check tokens containing '"' or '\' explicitly
            for tid in self.str_special_ids:
                if _advance_text(state, self.id_to_text[tid]) is not None:
                    out.append(tid)
            return out

        return []

    def mask_logits(self, logits: Any, states: list[DFAState]) -> Any:
        """Masks disallowed tokens to -inf in a `(B, V)` PyTorch logits tensor."""
        import torch

        masked = torch.full_like(logits, float("-inf"))
        for b, st in enumerate(states):
            allowed = self.allowed_token_ids(st)
            if not allowed:
                masked[b] = logits[b]
            else:
                idx = torch.tensor(allowed, dtype=torch.long, device=logits.device)
                masked[b, idx] = logits[b, idx]
        return masked
