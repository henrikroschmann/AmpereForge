#!/usr/bin/env python3
"""Measure warm agent return after intervening sessions (text-only, no tool execution).

VLLM_API and key select the DIRECT backend for model discovery and /tokenize.
Optional AMPERE_TEST_API and AMPERE_GATEWAY_KEY select the gateway for chat only.
Use a dedicated local test server. No content/keys are written to the report.
"""
import argparse
import json
import os
from pathlib import Path
import time
import urllib.request
from urllib.parse import urlsplit
from uuid import uuid4

import harness
from agent_context_ladder import calibrated_doc, collect
from offload_evidence import capture, evidence


def frames(api, key, session, payload, timeout):
    request = urllib.request.Request(api.rstrip("/").removesuffix("/v1") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "X-Ampere-Session": session})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                return
            frame = json.loads(body)
            if "error" in frame:
                raise RuntimeError("error SSE frame")
            yield frame
    raise ConnectionError("incomplete SSE stream")


def run_turn(api, key, session, model, history, target, expected, timeout):
    payload = {"model": model, "messages": history, "max_tokens": 64,
               "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": False}}
    result = collect(frames(api, key, session, payload, timeout))
    row = {**result["stats"]}
    row["passed"] = (target <= row["prompt_tokens"] <= target + 4096
                     and result["content"].strip() == expected
                     and result["finish"] == "stop" and not result["calls"])
    if row["passed"]:
        history.append({"role": "assistant", "content": result["content"]})
    return row


def local_api(api):
    parsed = urlsplit(api)
    return (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "::1")
            and not parsed.username and not parsed.password and not parsed.query
            and not parsed.fragment and parsed.path in ("", "/", "/v1", "/v1/"))


def offload_snapshot():
    try:
        return capture(harness.samples(timeout=5))
    except (OSError, ValueError, LookupError):
        return {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depth", type=int, default=175000)
    p.add_argument("--interference-depth", type=int, default=32000)
    p.add_argument("--gap", type=float, default=10)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--offload-evidence", action="store_true", help="Record comparable native transfer counter deltas")
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--seed", type=int, default=3090)
    p.add_argument("--tag", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (a.repeat < 1 or a.timeout < 1 or not 0 <= a.gap <= 3600
            or not 1000 <= a.depth <= 192000
            or not 1000 <= a.interference_depth <= 192000):
        p.error("invalid context, gap, repeat or timeout")
    api = os.getenv("AMPERE_TEST_API") or harness.base_url()
    if not local_api(api) or not local_api(harness.base_url()):
        p.error("chat and tokenizer endpoints must be numeric loopback HTTP origins")
    key = os.environ.get("AMPERE_GATEWAY_KEY") if os.getenv("AMPERE_TEST_API") else harness.client_key()
    if not key:
        p.error("gateway key missing")
    model = harness.model()
    report = {"schema": 1, "tag": a.tag, "depth": a.depth,
              "interference_depth": a.interference_depth, "gap_s": a.gap, "rows": []}
    run = uuid4().hex
    for i in range(a.repeat):
        histories, docs, facts = {}, {}, {}
        for label, target in (("A", a.depth), ("B", a.interference_depth)):
            docs[label], facts[label], _ = calibrated_doc(
                model, a.seed + i * 2 + (label == "B"), target, a.timeout)
            histories[label] = [{"role": "system", "content": f"Session {run}-{i}-{label}. Follow the user instructions."}]
        for phase, label, fact_index in (("cold", "A", 0), ("warm", "A", 1),
                                         ("interference", "B", 0), ("return", "A", 2)):
            if phase == "return":
                time.sleep(a.gap)
            target = a.depth if label == "A" else a.interference_depth
            history = histories[label]
            instruction = f"Return only the exact value of Repository fact {fact_index + 1}."
            text = docs[label] + "\n\n" + instruction if len(history) == 1 else instruction
            history.append({"role": "user", "content": text})
            before = offload_snapshot() if a.offload_evidence else None
            try:
                row = run_turn(api, key, f"{run}-{i}-{label}", model, history,
                               target, facts[label][fact_index], a.timeout)
            except Exception as exc:
                row = {"passed": False, "error": type(exc).__name__}
                if hasattr(exc, "code"):
                    row["http_status"] = exc.code
            if a.offload_evidence:
                row["offload"] = evidence(before, offload_snapshot())
            row.update(trial=i, phase=phase, session=label, target_input_tokens=target)
            report["rows"].append(row)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.output.with_name(a.output.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(a.output)
            print(json.dumps(row), flush=True)
            if not row["passed"]:
                # Do not continue a broken append-only history or silently skip rows.
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
