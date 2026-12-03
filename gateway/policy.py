"""Pure queue policy and token budget helpers; no GPU or network dependency."""
import math


def choose_waiting(jobs, last_session, now, *, window=3, max_overtakes=1, max_wait=15):
    """Return a queue index, never mutate jobs. Session ID is only an affinity hint."""
    if not jobs:
        raise ValueError("empty queue")
    if window < 1 or max_overtakes < 0 or max_wait < 0:
        raise ValueError("invalid policy limits")
    if not last_session or window == 1 or max_overtakes == 0:
        return 0
    for i, job in enumerate(jobs[:window]):
        # A candidate cannot jump ANY older protected job, not just the head.
        if job.session == last_session:
            return i
        if job.overtakes >= max_overtakes or now - job.queued >= max_wait:
            return 0
    return 0


def output_budget(data):
    """Strict preflight requires an explicit positive output cap, never truncation."""
    if data.get("truncate_prompt_tokens") is not None:
        raise ValueError("prompt truncation is not allowed in strict mode")
    caps = [data[k] for k in ("max_tokens", "max_completion_tokens")
            if data.get(k) is not None]
    if not caps or any(type(n) is not int or n <= 0 for n in caps):
        raise ValueError("strict preflight requires an explicit positive output cap")
    if len(set(caps)) != 1:
        raise ValueError("conflicting output caps")
    return caps[0]


def check_context(rendered, output, context, lookahead):
    ids = rendered.get("token_ids") if isinstance(rendered, dict) else None
    if not isinstance(ids, list) or not ids:
        raise ValueError("renderer did not return token IDs")
    if len(ids) + output + lookahead > context:
        raise OverflowError("rendered input + requested output + reserve exceeds context")
    return len(ids)


METRIC_NAMES = (
    "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total",
    "vllm:prefix_cache_queries", "vllm:prefix_cache_hits",
    "vllm:prefix_cache_queries_total", "vllm:prefix_cache_hits_total",
)


def parse_metrics(text):
    """Unknown/invalid samples stay unknown, never interpreted as an idle engine."""
    values, invalid = {}, set()
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("{", 1)[0].split()
        if not parts or parts[0] not in METRIC_NAMES:
            continue
        name = parts[0]
        try:
            value = float(line.rsplit("}", 1)[-1].split()[0] if "}" in line else line.split()[1])
            if not math.isfinite(value) or value < 0:
                raise ValueError
        except (IndexError, ValueError):
            invalid.add(name)
            continue
        values[name] = values.get(name, 0) + value
    return {name: None if name in invalid else values.get(name) for name in METRIC_NAMES}


def is_idle(values):
    return all(values.get(name) == 0 for name in METRIC_NAMES[:2])
