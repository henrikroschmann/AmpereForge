#!/usr/bin/env python3
"""Offline prefix-retention policy replay; NOT a GPU allocator or benchmark.

Each trace key denotes one verified append-only prefix lineage in a single
model/template/cache namespace. Blocks are equal-sized abstract units. Retain
only a contiguous prefix; evict suffix blocks. No cross-lineage sharing,
recurrent state, draft buffers, transfer or execution concurrency is modeled.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass
class Resident:
    blocks: int
    last_use: float
    rebuild_ms: float
    reuses: int = 0


def valid_number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def replay(events, capacity, policy, horizon=30.0):
    if type(capacity) is not int or capacity < 1:
        raise ValueError("positive integer capacity required")
    if policy not in ("lru", "cost") or not valid_number(horizon) or horizon <= 0:
        raise ValueError("invalid policy or horizon")
    cache = {}
    used = hits = misses = evictions = rejected = 0
    recompute_ms = cold_ms = 0.0
    last_time = 0.0
    rows = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("event must be an object")
        key, blocks = event.get("prefix"), event.get("blocks")
        now, cost = event.get("at_s"), event.get("rebuild_ms_per_block")
        if (not isinstance(key, str) or not key or len(key) > 128
                or type(blocks) is not int or blocks < 1
                or not valid_number(now) or now < last_time or not valid_number(cost)):
            raise ValueError("invalid trace event or nonmonotonic time")
        last_time = now
        if blocks > capacity:
            rejected += 1
            rows.append({"prefix": key, "status": "oversized", "requested_blocks": blocks})
            continue
        resident = cache.get(key)
        available = min(resident.blocks, blocks) if resident else 0
        needed = blocks - available
        while used + needed > capacity:
            # Never evict the active request's cached prefix. Each candidate is
            # a suffix: this keeps all retained lineages contiguous.
            candidates = [(k, r) for k, r in cache.items() if k != key]
            if not candidates:
                raise AssertionError("capacity invariant violated")
            if policy == "lru":
                victim, entry = min(candidates, key=lambda p: (p[1].last_use, p[0]))
            else:
                # Heuristic: prior reuse count and recency proxy return likelihood.
                # Equal-sized blocks, so cost/byte ranking reduces to cost/block.
                def score(pair):
                    k, r = pair
                    return (r.rebuild_ms * (1 + math.log1p(r.reuses)) /
                            (1 + (now - r.last_use) / horizon), r.last_use, k)
                victim, entry = min(candidates, key=score)
            n = min(entry.blocks, used + needed - capacity)
            entry.blocks -= n
            used -= n
            evictions += n
            if entry.blocks == 0:
                del cache[victim]
        if resident is None:
            cache[key] = Resident(blocks, now, cost)
        else:
            resident.blocks = max(resident.blocks, blocks)
            resident.last_use = now
            resident.rebuild_ms = cost
            resident.reuses += int(available > 0)
        used += needed
        hits += available
        misses += needed
        cold_ms += blocks * cost
        recompute_ms += needed * cost
        assert used == sum(r.blocks for r in cache.values()) <= capacity
        rows.append({"prefix": key, "status": "served", "hit_blocks": available,
                     "miss_blocks": needed, "resident_blocks": used,
                     "estimated_recompute_ms": needed * cost})
    return {"policy": policy, "capacity_blocks": capacity, "hit_blocks": hits,
            "miss_blocks": misses, "evicted_blocks": evictions, "rejected": rejected,
            "hit_fraction": hits / (hits + misses) if hits + misses else None,
            "estimated_cold_ms": cold_ms, "estimated_recompute_ms": recompute_ms,
            "estimated_saved_ms": cold_ms - recompute_ms, "rows": rows}


def demo():
    return [{"prefix": key, "blocks": size, "at_s": at, "rebuild_ms_per_block": cost}
            for key, size, at, cost in (("A", 8, 0, 10), ("B", 3, 1, 1),
                                        ("C", 4, 2, 1), ("A", 8, 3, 10))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", type=Path, help="JSON array of synthetic lineage events; omit for demo")
    p.add_argument("--capacity", type=int, default=12)
    p.add_argument("--horizon", type=float, default=30)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    events = json.loads(a.trace.read_text()) if a.trace else demo()
    if not isinstance(events, list):
        p.error("trace must be a JSON array")
    report = {"schema": 1, "kind": "offline-estimate-not-gpu-measurement",
              "results": [replay(events, a.capacity, policy, a.horizon) for policy in ("lru", "cost")]}
    output = json.dumps(report, indent=2) + "\n"
    if a.output:
        a.output.write_text(output)
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
