#!/usr/bin/env python3
"""Measure long-context decode on a fixed synthetic code prompt, using actual usage.

This is a throughput probe, not a coding quality benchmark. Generated source is
never executed; syntax and the requested function name are checked only.
"""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import harness
from agent_context_ladder import calibrated_doc, collect, delta_metrics, metrics


def inspect_source(text):
    # Parse a fenced Python block or raw source; never execute model output.
    match = re.search(r"\x60\x60\x60(?:python)?\s*\n(.*?)\x60\x60\x60", text, re.S)
    source = match.group(1) if match else text
    try:
        tree = ast.parse(source)
        syntax_ok = True
        function_ok = any(isinstance(n, ast.FunctionDef) and n.name == "merge_intervals"
                          for n in tree.body)
    except (SyntaxError, ValueError, RecursionError):
        syntax_ok = function_ok = False
    return {"syntax_ok": syntax_ok, "function_present": function_ok,
            "output_sha256": hashlib.sha256(text.encode()).hexdigest()}


def run_case(model, depth, seed, max_context, output_tokens, timeout):
    row = {"target_input_tokens": depth, "seed": seed, "passed": False}
    try:
        doc, _, count = calibrated_doc(model, seed, depth, timeout)
        row["document_tokens"] = count
        messages = [
            {"role": "system", "content": f"Benchmark session {seed}. Produce Python source."},
            {"role": "user", "content": doc + (
                "\nImplement merge_intervals(intervals) in Python. Merge overlapping "
                "closed integer intervals. Include docstrings, input validation, "
                "complexity discussion in comments and at least ten useful unittest "
                "cases, including duplicates, negative bounds and empty input. "
                "Return a single Python module, no prose.")},
        ]
        payload = {"model": model, "messages": messages, "max_tokens": output_tokens,
                   "temperature": 0, "stream": True,
                   "stream_options": {"include_usage": True},
                   "chat_template_kwargs": {"enable_thinking": False}}
        before = metrics()
        result = collect(harness.stream("/v1/chat/completions", payload, timeout=timeout))
        row.update(result["stats"])
        row["metric_delta"] = delta_metrics(before, metrics())
        row.update(inspect_source(result["content"]))
        p, o = row["prompt_tokens"], row["completion_tokens"]
        row["input_depth_ok"] = depth <= p <= depth + 4096 and p + output_tokens <= max_context
        row["passed"] = (row["input_depth_ok"] and 256 <= o <= output_tokens
                         and result["finish"] == "stop" and row["syntax_ok"]
                         and row["function_present"] and not result["calls"])
        if not row["passed"]:
            row["error"] = "context, output length, finish or syntax gate failed"
    except Exception as exc:
        row["error"] = type(exc).__name__
        if hasattr(exc, "code"):
            row["http_status"] = exc.code
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--depths", nargs="+", type=int, default=[32000, 96000, 128000, 175000])
    p.add_argument("--max-context", type=int, default=196608)
    p.add_argument("--output-tokens", type=int, default=1536)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--seed", type=int, default=13090)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--tag", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.repeat < 1 or a.timeout < 1 or a.output_tokens < 256 or any(
        d < 1000 or d + 4096 + a.output_tokens > a.max_context for d in a.depths
    ):
        p.error("invalid repeat, timeout or context/output budget")
    model = harness.model()
    report = {"schema": 1, "tag": a.tag, "model": model, "output_budget": a.output_tokens,
              "max_context_requested": a.max_context, "rows": []}
    for depth in a.depths:
        for i in range(a.repeat):
            row = run_case(model, depth, a.seed + depth * 1000 + i,
                           a.max_context, a.output_tokens, a.timeout)
            report["rows"].append(row)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.output.with_name(a.output.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(a.output)
            print(json.dumps(row), flush=True)
    return 0 if all(r["passed"] for r in report["rows"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
