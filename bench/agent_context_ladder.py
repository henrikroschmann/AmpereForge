#!/usr/bin/env python3
"""Long-context OpenAI chat ladder for HyperQwen (stdlib, upstream harness).

Requires vLLM /tokenize and streamed usage. No private source or external images.
Run against a dedicated server; every row is a cold synthetic prompt plus a
tool-result follow-up. --text-only is the no-vision control. Output JSON contains
metrics and verdicts, not prompt content, tool arguments, responses or API keys.
"""
import argparse
import base64
import json
import random
import re
import time
from pathlib import Path

import harness
from vision_smoke import marker_png

TOOL = {
    "type": "function",
    "function": {
        "name": "record_probe",
        "description": "Record the three repository facts and image panel colors.",
        "parameters": {
            "type": "object",
            "properties": {
                "facts": {"type": "array", "items": {"type": "string"}},
                "colors": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["facts", "colors"],
            "additionalProperties": False,
        },
    },
}
COLORS = ("red", "green", "blue", "yellow")
METRICS = (
    "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
    "vllm:num_preemptions_total", *harness.SPEC,
)


def corpus(seed, n):
    rng = random.Random(seed)
    facts = ["probe-" + format(rng.getrandbits(64), "016x") for _ in range(3)]
    lines = []
    for i in range(n):
        if i in (n // 10, n // 2, n * 9 // 10):
            j = (n // 10, n // 2, n * 9 // 10).index(i)
            lines.append(f"Repository fact {j + 1}: {facts[j]}.")
        lines.append(
            f"Module M{i:06d}: review handler {rng.getrandbits(48):012x}; "
            f"test batch {rng.randrange(100000)}; preserve ordering and validate inputs."
        )
    return "\n".join(lines), facts


def count_tokens(model, text, timeout):
    result = harness.post("/tokenize", {"model": model, "prompt": text}, timeout=timeout)
    count = result.get("count")
    if not isinstance(count, int) or count <= 0:
        raise ValueError("tokenizer did not return a positive count")
    return count


def calibrated_doc(model, seed, target, timeout):
    # Budget text at target; template/tools/image add tokens. Actual usage is
    # authoritative, and every row has a bounded overshoot gate.
    n = max(20, target // 28)
    for _ in range(7):
        doc, facts = corpus(seed, n)
        count = count_tokens(model, doc, timeout)
        if target <= count <= target + 192:
            return doc, facts, count
        n = max(20, round(n * (target + 96) / count))
    raise ValueError("could not calibrate document token count")


def metrics():
    try:
        return harness.metrics(*METRICS)
    except (OSError, ValueError, LookupError):
        return {}


def delta_metrics(before, after):
    return {k: after[k] - before[k] for k in before.keys() & after.keys()
            if after[k] >= before[k]}


def collect(frames, clock=time.monotonic):
    start = clock()
    first = last = None
    content, reasoning, calls = [], [], {}
    usage, finish = None, None
    for frame in frames:
        if frame.get("usage"):
            usage = frame["usage"]
        for choice in frame.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("unexpected extra choice")
            d = choice.get("delta") or {}
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
            text = d.get("content") or ""
            thought = d.get("reasoning_content") or d.get("reasoning") or ""
            chunks = d.get("tool_calls") or []
            if text or thought or chunks:
                now = clock()
                first = now if first is None else first
                last = now
            content.append(text)
            reasoning.append(thought)
            for tc in chunks:
                item = calls.setdefault(tc["index"], {"id": "", "type": "function",
                    "function": {"name": "", "arguments": ""}})
                item["id"] += tc.get("id") or ""
                f = tc.get("function") or {}
                item["function"]["name"] += f.get("name") or ""
                item["function"]["arguments"] += f.get("arguments") or ""
    elapsed = clock() - start
    if first is None or finish is None or not isinstance(usage, dict):
        raise ValueError("missing output, finish reason or streamed usage")
    prompt, output = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not isinstance(prompt, int) or not isinstance(output, int) or prompt <= 0 or output <= 0:
        raise ValueError("missing valid token counts")
    seconds = last - first
    return {
        "content": "".join(content), "reasoning": "".join(reasoning),
        "calls": [calls[k] for k in sorted(calls)], "finish": finish,
        "stats": {"prompt_tokens": prompt, "completion_tokens": output,
                  "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  "ttft_s": first - start, "elapsed_s": elapsed,
                  "decode_tps_approx": output / seconds if seconds > 0 else None,
                  "end_to_end_tps": output / elapsed if elapsed > 0 else None,
                  "finish_reason": finish},
    }


def chat(model, messages, timeout, tools=True):
    payload = {"model": model, "messages": messages, "max_tokens": 256,
               "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        payload.update(tools=[TOOL], tool_choice="auto")
    return collect(harness.stream("/v1/chat/completions", payload, timeout=timeout))


def validate_probe(result, facts, colors):
    calls = result["calls"]
    if result["finish"] != "tool_calls" or len(calls) != 1:
        return False
    call = calls[0]
    if not call["id"] or call["function"]["name"] != "record_probe":
        return False
    try:
        args = json.loads(call["function"]["arguments"])
    except (ValueError, TypeError):
        return False
    return args == {"facts": facts, "colors": colors}


def run_case(model, target, seed, text_only, max_context, timeout):
    row = {"target_input_tokens": target, "seed": seed, "vision": not text_only,
           "passed": False}
    try:
        doc, facts, count = calibrated_doc(model, seed, target, timeout)
        row["document_tokens"] = count
        colors = [] if text_only else random.Random(seed ^ 0xA51).sample(COLORS, 3)
        instructions = (
            "\nFind repository facts 1, 2 and 3 in the document. Call record_probe "
            "exactly once with those three values in order and "
            + ("an empty colors array." if text_only else
               "the three image panel colors from left to right, lowercase.")
        )
        user = doc + instructions
        if not text_only:
            png = base64.b64encode(marker_png(" ".join(colors))).decode("ascii")
            user = [{"type": "text", "text": user},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]
        messages = [{"role": "system", "content": f"Benchmark session {seed}. Follow the user instructions."},
                    {"role": "user", "content": user}]
        before = metrics()
        first = chat(model, messages, timeout)
        row["first"] = first["stats"]
        middle = metrics()
        row["first_metric_delta"] = delta_metrics(before, middle)
        p = first["stats"]["prompt_tokens"]
        row["input_depth_ok"] = target <= p <= target + 4096 and p + 256 <= max_context
        row["tool_ok"] = validate_probe(first, facts, colors)
        if not row["tool_ok"] or not row["input_depth_ok"]:
            row["error"] = "tool validation or actual context depth failed"
            return row
        nonce = "ack-" + format(random.Random(seed ^ 0xB52).getrandbits(64), "016x")
        messages.extend([
            {"role": "assistant", "content": first["content"] or None,
             "tool_calls": first["calls"]},
            {"role": "tool", "tool_call_id": first["calls"][0]["id"],
             "content": json.dumps({"receipt": nonce})},
            {"role": "user", "content": "Reply with only the receipt from the tool result."},
        ])
        second = chat(model, messages, timeout, tools=True)
        row["followup"] = second["stats"]
        row["followup_metric_delta"] = delta_metrics(middle, metrics())
        q = second["stats"]["prompt_tokens"]
        row["followup_ok"] = (second["finish"] == "stop" and not second["calls"]
                              and second["content"].strip() == nonce
                              and q >= p and q + 256 <= max_context)
        row["passed"] = row["followup_ok"]
        if not row["passed"]:
            row["error"] = "tool-result continuation or context boundary failed"
    except Exception as exc:
        # Keep server errors visible without dumping payloads or credentials.
        row["error"] = type(exc).__name__
        if hasattr(exc, "code"):
            row["http_status"] = exc.code
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[32000, 96000, 128000, 175000])
    parser.add_argument("--max-context", type=int, default=196608)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3090)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--tag", required=True, help="Record deployment/quant/cache configuration")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.timeout < 1 or any(d < 1000 or d + 4096 + 512 > args.max_context for d in args.depths):
        parser.error("depths must leave 4608 tokens of template/vision/output headroom")
    model = harness.model()
    report = {"schema": 1, "tag": args.tag, "model": model,
              "max_context_requested": args.max_context, "rows": []}
    for depth in args.depths:
        for i in range(args.repeat):
            row = run_case(model, depth, args.seed + depth * 1000 + i,
                           args.text_only, args.max_context, args.timeout)
            report["rows"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_name(args.output.name + ".tmp")
            tmp.write_text(json.dumps(report, indent=2) + "\n")
            tmp.replace(args.output)
            print(json.dumps(row), flush=True)
    return 0 if all(row["passed"] for row in report["rows"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
