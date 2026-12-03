#!/usr/bin/env python3
"""Opt-in native queue pressure test for an isolated HyperQwen instance.

Exercises independent text requests, observes engine queue gauges, verifies
overload and recovery. No generated code is executed; no prompt/output logged.
Not a cancellation or GPU-memory proof. Run only with bounded admission enabled.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import urllib.error

import harness
from agent_context_ladder import calibrated_doc

RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV = "vllm:kv_cache_usage_perc"
PREEMPT = "vllm:num_preemptions_total"
NAMES = (RUNNING, WAITING, KV, PREEMPT)


def snapshot():
    return harness.metrics(*NAMES)


def request(model, text, timeout, output):
    t = time.monotonic()
    try:
        response = harness.post("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": text}],
            "max_tokens": output, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=timeout)
        usage = response["usage"]
        choice = response["choices"][0]
        return {"status": 200, "elapsed_s": time.monotonic() - t,
                "prompt_tokens": usage["prompt_tokens"],
                "completion_tokens": usage["completion_tokens"],
                "finish": choice["finish_reason"],
                "has_output": bool(choice["message"].get("content"))}
    except urllib.error.HTTPError as exc:
        status = exc.code
        exc.close()
        return {"status": status, "elapsed_s": time.monotonic() - t}
    except Exception as exc:
        return {"status": None, "error": type(exc).__name__,
                "elapsed_s": time.monotonic() - t}


def verdict(rows, samples, initial, final, recovery, depth, max_context):
    successes = [r for r in rows if r.get("status") == 200]
    overload = sum(r.get("status") == 503 for r in rows)
    max_running = max((s.get(RUNNING, -1) for s in samples), default=-1)
    max_waiting = max((s.get(WAITING, -1) for s in samples), default=-1)
    required = (RUNNING, WAITING, KV, PREEMPT)
    telemetry = bool(samples) and all(k in initial and k in final for k in required)
    telemetry = telemetry and all(all(k in s for k in required) for s in samples)
    delta = (final[PREEMPT] - initial[PREEMPT]) if telemetry else None
    checks = {
        "telemetry_available": telemetry,
        "queue_observed": max_waiting >= 1,
        "one_active_sequence": 0 <= max_running <= 1,
        "overload_rejected": overload >= 1,
        "successful_request": bool(successes),
        "only_success_or_overload": all(r.get("status") in (200, 503) for r in rows),
        "valid_success": bool(successes) and all(
            r.get("has_output") and r.get("finish") in ("stop", "length")
            and depth <= r.get("prompt_tokens", -1) <= depth + 4096
            and 0 < r.get("completion_tokens", 0)
            and r["prompt_tokens"] + r["completion_tokens"] <= max_context
            for r in successes),
        "no_preemption_delta": delta == 0,
        "idle_recovery": final.get(RUNNING) == 0 and final.get(WAITING) == 0,
        "post_burst_request": recovery.get("status") == 200 and recovery.get("has_output") is True,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "peak_running": max_running, "peak_waiting": max_waiting,
            "overload_count": overload, "preemption_delta": delta}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, default=32000)
    p.add_argument("--clients", type=int, default=6)
    p.add_argument("--max-context", type=int, default=196608)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--seed", type=int, default=73190)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not (2 <= a.clients <= 12 and a.depth >= 1000 and a.depth + 4608 <= a.max_context
            and a.timeout > 0):
        p.error("invalid clients, depth or timeout")
    model = harness.model()
    docs = []
    for i in range(a.clients):
        doc, _, _ = calibrated_doc(model, a.seed + i, a.depth, a.timeout)
        docs.append(f"Independent probe {a.seed + i}.\n{doc}\n"
                    "Write a concise Python docstring explaining stable sorting and its complexity.")
    initial = snapshot()
    if initial.get(RUNNING) != 0 or initial.get(WAITING) != 0:
        raise SystemExit("Engine must be idle and expose queue metrics before the test")
    samples, errors = [], []
    stop = threading.Event()
    start = time.monotonic()
    def sampler():
        while not stop.is_set():
            try:
                samples.append({"elapsed_s": time.monotonic() - start, **snapshot()})
            except Exception as exc:
                errors.append(type(exc).__name__)
            stop.wait(0.5)
    monitor = threading.Thread(target=sampler, daemon=True)
    monitor.start()
    barrier = threading.Barrier(a.clients)
    def client(text):
        barrier.wait(timeout=30)
        return request(model, text, a.timeout, 256)
    try:
        with ThreadPoolExecutor(max_workers=a.clients) as pool:
            rows = list(pool.map(client, docs))
    finally:
        stop.set()
        monitor.join()
    # Let asynchronously cancelled/rejected work settle; require observed idle.
    final = {}
    for _ in range(20):
        try:
            final = snapshot()
        except Exception as exc:
            errors.append(type(exc).__name__)
        if final.get(RUNNING) == 0 and final.get(WAITING) == 0:
            break
        time.sleep(0.5)
    recovery = request(model, "Reply with the word ready.", 60, 16)
    result = verdict(rows, samples, initial, final, recovery, a.depth, a.max_context)
    if errors:
        result["passed"] = False
        result["checks"]["no_sampling_errors"] = False
    report = {"schema": 1, "model": model, "depth": a.depth, "clients": a.clients,
              "rows": rows, "initial": initial, "samples": samples, "final": final,
              "sampling_errors": errors, "recovery": recovery, "result": result}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
