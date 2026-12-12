"""PROTOCOL_V2 E2 run-record schema (docs/eval/ATTESTATION.md, level E2) -- the ONE place it is defined.

ATTESTATION.md E2: "For every request: full prompt token ids, generated token ids, text, seed, sampling parameters,
timings (prefill ms, per-token decode ms), stop reason, and the server's served-identity assertion (`/v1/models` +
build hash, checked three times per launch, PROTOCOL_V2 §1)."

Every v2 suite builds its per-request record with `item_record(...)` and its file header with `header_record(...)`;
`validate(rec)` rejects a record that lacks a required key. Fields the server does not return yet are recorded as
None and listed in `missing_e2` (never silently dropped), so a run made before the engine exposes token ids is
visibly incomplete rather than quietly non-attestable.

Engine status at 2026-12-06 (cuda/server/server.cpp non-streaming path): the response carries usage, `timings`
{prefill_ms, decode_ms, tokens_per_second, tokens_per_verify}, `spec_profile`; it does NOT return prompt token ids,
generated token ids or per-token decode times. Those keys are read from the response if a later engine adds them
(`prompt_token_ids` / `token_ids` at top level or in choices[0], `timings.per_token_ms`).

Restricted suites (GPQA, HLE): the record holds the prompt only as sha256 (`prompt_sha256`); the generated text is
kept in the private results file, which is never committed (results live under $V41_WORK, outside the repo).
"""
from __future__ import annotations

import hashlib
import json
import zlib

SCHEMA = "v2.e2.1"
SUBSET_SEED = 20261206          # PROTOCOL_V2 §1: "The subset seed is **20261206**."

ITEM_KEYS = (
    "type", "schema", "suite", "item_id", "sample", "seed", "attempt",
    "prompt_sha256", "prompt_token_ids", "n_prompt_tokens",
    "generated_token_ids", "n_generated_tokens", "content", "reasoning_content", "tool_calls",
    "sampling", "timings", "stop_reason", "stop_reason_server",
    "served_model", "identity_ref", "response_id", "spec_profile",
    "loop", "outcome", "result", "missing_e2", "error", "at",
)
HEADER_KEYS = ("type", "schema", "suite", "protocol_sha256", "harness", "identity_start", "expected_model", "seqmax",
               "data", "item_ids_sha256", "n_items", "subset_seed", "sampling_base", "argv", "started")
E2_REQUIRED = ("prompt_token_ids", "generated_token_ids", "content", "seed", "sampling", "timings", "stop_reason",
               "served_model")


def item_seed(suite: str, item_id: str, sample: int = 0) -> int:
    """PROTOCOL_V2 §1: "Every item gets a fixed seed = crc32(`suite/item_id/sample`)." (zlib.crc32, unsigned)."""
    return zlib.crc32(f"{suite}/{item_id}/{sample}".encode("utf-8")) & 0xFFFFFFFF


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def messages_sha256(messages: list[dict]) -> str:
    return sha256_text(json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def _first(d: dict, *keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return None


def item_record(*, suite: str, item_id: str, sample: int, seed: int, messages: list[dict], sampling: dict,
                response: dict | None, identity_ref: str, at: str, attempt: int = 1, error: str | None = None,
                result: dict | None = None, loop: dict | None = None, outcome: str | None = None) -> dict:
    """Build the per-request E2 record from an OpenAI-style response (common.Server.chat output) or an error."""
    r = response or {}
    ch = (r.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = r.get("usage") or {}
    tim = dict(r.get("timings") or {})
    if r.get("_latency_s") is not None:
        tim["client_latency_s"] = r["_latency_s"]
    # v41_server "return_token_ids": true (ops/engine/e2_ids.patch) puts per-token wall ms in choices[0].token_ms
    # (parallel to token_ids; [0] includes prefill); the E2 record keeps it under timings.per_token_ms.
    if "per_token_ms" not in tim and _first(ch, "token_ms") is not None:
        tim["per_token_ms"] = ch["token_ms"]
    gen_ids = _first(ch, "token_ids", "generated_token_ids") or _first(r, "token_ids", "generated_token_ids")
    ntok = usage.get("completion_tokens")
    fr_server = ch.get("finish_reason")
    # v41_server reports "stop" even at the cap (run.py note): derive "length" from the token count.
    stop = None if not r else ("length" if (ntok or 0) >= sampling.get("max_tokens", 1 << 62) else fr_server)
    rec = {
        "type": "item", "schema": SCHEMA, "suite": suite, "item_id": item_id, "sample": sample, "seed": seed,
        "attempt": attempt, "prompt_sha256": messages_sha256(messages),
        "prompt_token_ids": _first(r, "prompt_token_ids") or _first(ch, "prompt_token_ids"),
        "n_prompt_tokens": usage.get("prompt_tokens"),
        "generated_token_ids": gen_ids, "n_generated_tokens": ntok,
        "content": msg.get("content"), "reasoning_content": msg.get("reasoning_content"),
        "tool_calls": msg.get("tool_calls"), "sampling": sampling, "timings": tim or None,
        "stop_reason": stop, "stop_reason_server": fr_server, "served_model": r.get("model"),
        "identity_ref": identity_ref, "response_id": r.get("id"), "spec_profile": r.get("spec_profile"),
        "loop": loop, "outcome": outcome, "result": result, "error": error, "at": at,
    }
    miss = [k for k in E2_REQUIRED if rec.get(k) is None]
    if rec["timings"] is not None and "per_token_ms" not in rec["timings"]:
        miss.append("timings.per_token_ms")
    rec["missing_e2"] = miss
    validate(rec)
    return rec


def header_record(**kw) -> dict:
    h = {"type": "header", "schema": SCHEMA, **kw}
    missing = [k for k in HEADER_KEYS if k not in h]
    if missing:
        raise ValueError(f"header lacks {missing}")
    return h


def validate(rec: dict) -> None:
    if rec.get("type") == "item":
        missing = [k for k in ITEM_KEYS if k not in rec]
        extra = [k for k in rec if k not in ITEM_KEYS]
        if missing or extra:
            raise ValueError(f"item record schema mismatch: missing {missing} extra {extra}")
