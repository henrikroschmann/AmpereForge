"""Bounded, content-free session accounting for OpenAI-compatible responses."""
from collections import OrderedDict
from dataclasses import dataclass
import json
import time


def count(value):
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class Usage:
    prompt: int | None = None
    completion: int | None = None
    cached: int | None = None


def usage_of(frame):
    raw = frame.get("usage") if isinstance(frame, dict) else None
    if not isinstance(raw, dict):
        return None
    prompt = count(raw.get("prompt_tokens"))
    completion = count(raw.get("completion_tokens"))
    details = raw.get("prompt_tokens_details")
    cached = count(details.get("cached_tokens")) if isinstance(details, dict) else None
    if prompt is None or cached is not None and cached > prompt:
        cached = None
    return Usage(prompt, completion, cached)


class ResponseObserver:
    """Observe vLLM single-line SSE events or bounded non-stream JSON.

    Never mutate the forwarded response. Retain at most limit bytes of parsing
    buffer; discard oversized SSE lines and mark telemetry incomplete.
    """
    def __init__(self, streaming, limit=1024*1024):
        if limit < 1:
            raise ValueError("positive observer limit required")
        self.streaming = streaming
        self.limit = limit
        self.buffer = bytearray()
        self.discard = False
        self.incomplete = False
        self.done = False
        self.error = False
        self.usage = None

    def _frame(self, raw):
        try:
            frame = json.loads(raw)
        except (ValueError, RecursionError):
            self.incomplete = True
            return
        if not isinstance(frame, dict):
            self.incomplete = True
            return
        self.error |= "error" in frame
        usage = usage_of(frame)
        if usage is not None:
            self.usage = usage  # cumulative snapshot, never sum streamed usage

    def _line(self, raw):
        if not raw.startswith(b"data:"):
            return
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            self.done = True
        else:
            self._frame(payload)

    def feed(self, chunk):
        if not self.streaming:
            if not self.discard:
                if len(self.buffer) + len(chunk) <= self.limit:
                    self.buffer.extend(chunk)
                else:
                    self.buffer.clear()
                    self.discard = self.incomplete = True
            return
        # Process line by line without splitting an arbitrarily large chunk.
        start = 0
        while start < len(chunk):
            end = chunk.find(b"\n", start)
            stop = len(chunk) if end < 0 else end
            if not self.discard:
                if len(self.buffer) + stop - start > self.limit:
                    self.buffer.clear()
                    self.discard = self.incomplete = True
                else:
                    self.buffer.extend(chunk[start:stop])
            if end < 0:
                break
            if not self.discard:
                self._line(self.buffer)
            self.buffer.clear()
            self.discard = False
            start = end + 1

    def finish(self):
        if not self.streaming and not self.discard:
            self._frame(self.buffer)
        elif self.streaming and self.buffer:
            self.incomplete = True  # unterminated SSE line
        self.buffer.clear()
        return self.usage if not self.incomplete and not self.error else None


class SessionLedger:
    """LRU-bounded metadata only. Observed usage is not a cache residency map."""
    def __init__(self, capacity=128, clock=time.monotonic):
        if capacity < 1:
            raise ValueError("positive session capacity required")
        self.capacity = capacity
        self.clock = clock
        self.sessions = OrderedDict()

    def record(self, session, usage, completed):
        if not session:
            return
        now = self.clock()
        item = self.sessions.pop(session, None)
        if item is None:
            item = {"session": session, "requests": 0, "completed": 0,
                    "usage_reports": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "cache_reports": 0, "cache_eligible_prompt_tokens": 0,
                    "cached_tokens": 0, "last_cached_tokens": None, "last_seen": now}
        item["requests"] += 1
        item["last_seen"] = now
        if completed:
            item["completed"] += 1
            item["last_cached_tokens"] = usage.cached if usage else None
            if usage is not None and usage.prompt is not None and usage.completion is not None:
                item["usage_reports"] += 1
                item["prompt_tokens"] += usage.prompt
                item["completion_tokens"] += usage.completion
                if usage.cached is not None:
                    item["cache_reports"] += 1
                    item["cache_eligible_prompt_tokens"] += usage.prompt
                    item["cached_tokens"] += usage.cached
        self.sessions[session] = item
        if len(self.sessions) > self.capacity:
            self.sessions.popitem(last=False)

    def snapshot(self):
        now = self.clock()
        rows = []
        for item in reversed(self.sessions.values()):
            row = {k: v for k, v in item.items() if k != "last_seen"}
            denom = row["cache_eligible_prompt_tokens"]
            row["cache_hit_fraction"] = row["cached_tokens"] / denom if denom else None
            row["idle_s"] = round(max(0, now - item["last_seen"]), 3)
            rows.append(row)
        return {"capacity": self.capacity, "sessions": rows}
