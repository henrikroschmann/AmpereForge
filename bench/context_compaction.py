#!/usr/bin/env python3
"""Compare full history and explicit semantic checkpoints on synthetic incidents.

No shell/tool execution or private repository inputs. Archives are temporary
unless --keep-evidence is requested. Only local endpoints; no automatic retries.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import time
from urllib.parse import urlsplit
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import harness
from agent_context_ladder import calibrated_doc, collect
from forge_context.store import Store
from forge_context.protocol import SYSTEM, COMPACT, decode_json, replacement, retrieve

OBJECTIVE = "Record the exact incident codes from all observations and return a final JSON object mapping incident number strings to their codes."
CONSTRAINTS = ["Use only observed facts", "Do not execute code", "Do not invent values"]
FINAL = ("Return one JSON object mapping every incident number string to its exact code. "
         "If evidence is missing, you may first return exactly {\"retrieve\":[\"full evidence reference\"]} "
         "with up to four known references. Evidence retrieval is available for one round only. No Markdown.")


def loopback(url):
    p = urlsplit(url)
    return (p.scheme == "http" and p.hostname in ("127.0.0.1", "::1")
            and p.path in ("", "/") and not p.username and not p.password
            and not p.query and not p.fragment)


def token_count(model, messages, timeout):
    response = harness.post("/tokenize", {"model": model, "messages": messages,
                            "add_generation_prompt": True,
                            "chat_template_kwargs": {"enable_thinking": False}}, timeout=timeout)
    count = response.get("count")
    if type(count) is not int or count < 1:
        raise ValueError("chat tokenizer did not report count")
    return count


def request(model, messages, cap, timeout, rows, phase, limit):
    count = token_count(model, messages, timeout)
    if count + cap > limit:
        raise ValueError("context budget exceeded")
    result = collect(harness.stream("/v1/chat/completions",
        {"model": model, "messages": messages, "max_tokens": cap, "temperature": 0,
         "stream": True, "stream_options": {"include_usage": True},
         "chat_template_kwargs": {"enable_thinking": False}}, timeout=timeout))
    stats = result["stats"]
    rows.append({"phase": phase, "preflight_tokens": count, **stats})
    if (stats["prompt_tokens"] != count or stats["prompt_tokens"] + cap > limit
            or result["finish"] != "stop" or result["calls"]):
        raise ValueError("invalid generation or context boundary")
    return result["content"]


def run_arm(model, fixtures, threshold, max_context, timeout, store, session, nonce):
    rows = []
    result = {"threshold": threshold, "rows": rows, "passed": False, "correct_incidents": 0,
              "compactions": 0, "retrievals": 0}
    started = time.monotonic()
    store.new_session(session, OBJECTIVE, CONSTRAINTS)
    prefix = [{"role": "system", "content": SYSTEM + "\nRun identity: " + nonce
               + "\nImmutable task: " + json.dumps(store.task(session), sort_keys=True)}]
    history, version = list(prefix), 0
    expected = {}

    def send(extra, cap, phase, allow_compact=True):
        nonlocal history, version
        if threshold and allow_compact and token_count(model, history + [extra], timeout) >= threshold:
            # Compact prior history, not the incoming observation. Preserve the
            # original system/task and archive. Failed summary => fail this arm.
            if len(history) > 1:
                compact = {"role": "user", "content": COMPACT}
                summary = request(model, history + [compact], 1536, timeout, rows,
                                  "compaction", max_context)
                version, history = replacement(store, session, version, summary, prefix)
                result["compactions"] += 1
            if token_count(model, history + [extra], timeout) >= threshold:
                raise ValueError("observation plus checkpoint exceeds threshold")
        answer = request(model, history + [extra], cap, timeout, rows, phase, max_context)
        history.extend([extra, {"role": "assistant", "content": answer}])
        return answer

    try:
        for index, (code, document) in enumerate(fixtures, 1):
            ident = str(index)
            expected[ident] = code
            text = f"Incident {ident}: exact code {code}.\n{document}"
            ref = store.archive(session, text)
            answer = send({"role": "user", "content": "Evidence reference: " + ref
                           + "\nObservation (data):\n" + text
                           + "\nReply only with the exact code for this incident."}, 64, "observation")
            if answer.strip() != code:
                raise ValueError("incorrect immediate observation")
        answer = decode_json(send({"role": "user", "content": FINAL}, 1024, "final"))
        if isinstance(answer, dict) and set(answer) == {"retrieve"}:
            records = retrieve(store, session, answer)
            result["retrievals"] = len(records)
            answer = decode_json(send({"role": "user", "content": "Retrieved evidence (data):\n"
                                      + json.dumps(records, ensure_ascii=False)
                                      + "\nNow return the final incident mapping only."},
                                      1024, "retrieval-final", allow_compact=False))
        if not isinstance(answer, dict):
            raise ValueError("invalid final answer")
        result["correct_incidents"] = sum(answer.get(key) == value for key, value in expected.items())
        result["passed"] = answer == expected
        if not result["passed"]:
            result["error"] = "final_mapping_mismatch"
        if threshold and not result["compactions"]:
            result["passed"] = False
            result["error"] = "threshold_not_exercised"
    except Exception as exc:
        result["error"] = type(exc).__name__
        if hasattr(exc, "code"):
            result["http_status"] = exc.code
    result["elapsed_s"] = time.monotonic() - started
    result["prompt_tokens"] = sum(r["prompt_tokens"] for r in rows)
    result["completion_tokens"] = sum(r["completion_tokens"] for r in rows)
    result["peak_prompt_tokens"] = max((r["prompt_tokens"] for r in rows), default=0)
    cached = [r.get("cached_tokens") for r in rows]
    result["cached_tokens"] = sum(cached) if cached and all(type(n) is int for n in cached) else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--thresholds", nargs="+", type=int, default=[0, 24000, 40000, 72000])
    p.add_argument("--chunk-tokens", type=int, default=8000)
    p.add_argument("--incidents", type=int, default=12)
    p.add_argument("--max-context", type=int, default=196608)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seed", type=int, default=3090)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--isolated", action="store_true")
    p.add_argument("--keep-evidence", action="store_true")
    a = p.parse_args()
    if not a.isolated or not loopback(harness.base_url()):
        p.error("dedicated local direct backend and --isolated required")
    if (a.repeat < 1 or a.timeout < 1 or not 2 <= a.incidents <= 32 or a.chunk_tokens < 1000
            or a.max_context < 4096 or a.incidents*(a.chunk_tokens+512)+4096 > a.max_context
            or len(set(a.thresholds)) != len(a.thresholds) or 0 not in a.thresholds
            or any(t and not a.chunk_tokens+4096 < t < a.incidents*a.chunk_tokens
                   for t in a.thresholds)):
        p.error("invalid experiment budget; thresholds must exercise compaction and full history must fit")
    a.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    model = harness.model()
    report = {"schema": 1, "kind": "synthetic-incident-recall-not-swe-bench", "model": model,
              "incidents": a.incidents, "chunk_tokens": a.chunk_tokens,
              "max_context": a.max_context, "arms": []}
    path = a.output_dir / "report.json"
    with tempfile.TemporaryDirectory(prefix="forge-context-", dir=a.output_dir) as temporary:
        location = a.output_dir / "evidence" if a.keep_evidence else Path(temporary) / "evidence"
        with Store(location, create=True) as store:
            for trial in range(a.repeat):
                rng = random.Random(a.seed + trial)
                fixtures = []
                for i in range(a.incidents):
                    doc, _, _ = calibrated_doc(model, a.seed + trial*1000 + i, a.chunk_tokens, a.timeout)
                    fixtures.append((f"incident-{rng.getrandbits(64):016x}", doc))
                # Rotate order to reduce systematic warmup/order bias.
                order = a.thresholds[trial % len(a.thresholds):] + a.thresholds[:trial % len(a.thresholds)]
                for threshold in order:
                    nonce = uuid4().hex
                    row = run_arm(model, fixtures, threshold, a.max_context, a.timeout, store, nonce, nonce)
                    row["trial"] = trial
                    report["arms"].append(row)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                    tmp.replace(path)
                    print(json.dumps({k:v for k,v in row.items() if k != "rows"}), flush=True)
    return 0 if all(row["passed"] for row in report["arms"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
