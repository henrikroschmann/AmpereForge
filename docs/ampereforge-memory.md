# Forge Memory: cost-aware cache retention experiments

Status: offline policy model plus live response-side usage accounting. No vLLM eviction hook, GPU allocation change, persistent KV cache or performance claim in this revision.

## 1. Observe before controlling

The gateway observes the backend's reported prompt/completion/cache token counts without changing response bytes. SSE usage frames are cumulative snapshots: do not sum them within a request. Missing usage is unknown, not zero. Clients can request final usage with stream_options.include_usage=true. An explicit error frame followed by DONE is failed, not a successful cache sample. The observer bounds its parsing buffer to 1 MiB, marks malformed or oversized telemetry incomplete, and excludes incomplete usage. It handles the vLLM single-line SSE event format; it is not a general SSE parser.

The bounded in-memory ledger stores up to 128 pseudonymous session entries. It reports cache hits divided by input tokens **only over requests with reported cache usage** and exposes report counts. The queue board shows actual input, generated tokens and cached tokens separately from preflight estimates and output limits. GET /admin/sessions is protected by the shared gateway key. No prompt, response body or raw session ID is retained in history. Transient processing buffers do contain response bytes; metadata is not proof of residency, current free blocks or cross-session reuse. No session is pinned in the GPU by this feature.

## 2. Compare eviction candidates offline

```bash
python3 bench/cache_policy_replay.py
python3 -m unittest discover -s bench -p test_cache_policy_replay.py -v
```

The simulator accepts a JSON array of events:

```json
[
  {"prefix":"A","blocks":8,"at_s":0,"rebuild_ms_per_block":10},
  {"prefix":"B","blocks":3,"at_s":1,"rebuild_ms_per_block":1},
  {"prefix":"C","blocks":4,"at_s":2,"rebuild_ms_per_block":1},
  {"prefix":"A","blocks":8,"at_s":3,"rebuild_ms_per_block":10}
]
```

Use --trace, --capacity and --horizon to vary the model. The same prefix key must mean an exact verified append-only lineage in the same model/template/cache namespace. A session header alone is not sufficient. Different lineages do not share blocks in this simplified model. No private prompts or raw user identifiers in traces.

Both policies reserve the active working set, retain only contiguous prefixes and evict unprotected suffix blocks. LRU uses last access; cost mode estimates value from rebuilding cost per equal-sized block, prior observed reuse and recency. No future accesses are used in scoring. The output shows served/rejected events, hit blocks, evictions and estimated recomputation cost. The demo has 117 versus 87 estimated ms for LRU and cost respectively. If B returns instead of A, cost mode loses. These numbers are constructed examples and not GPU timings.

## 3. Calibrate and validate on the RTX 3090

First run the [session reuse probe](ampereforge-session-reuse.md). Collect actual cached input tokens, cold/warm TTFT, logical cache occupancy, physical VRAM, context sizes, and interference workloads. Enable prompt usage reporting. For a realistic replay, derive block sizes and effective logical capacity from the actual cache geometry, and estimate incremental prefill cost at multiple depths. TTFT difference is only a proxy and includes queue, tokenization and execution overhead; measure backend prefill directly where available. Do not equate cache tokens with physical bytes for hybrid/KVarN state.

Use distinct traces for tuning and evaluation. Compare returning long sessions, short interactive work, no-return sessions, burst arrivals and forks with divergent prefixes. Track avoided prefill, p95 completion time, starvation, cache misses and preemption. Include cases where the policy loses. The current model omits shared prefix trees, recurrent state/checkpoint constraints, draft KV, heterogeneous pages, host transfers and concurrent requests; it cannot establish that a given physical configuration fits.

## 4. Engine integration decision

Only introduce real retention after auditing the engine's exact KV block identities, cache namespace isolation, hybrid state ownership, eviction callbacks and telemetry. A candidate cache manager must remain within the engine's allocator and respect active-request references. Host spill/reload requires separately measured copy costs and bounded pinned RAM; no NVMe tier until restore is demonstrably cheaper than recomputation. Keep FIFO and native eviction as controls. Never force cache clearing, copy unverified pages, or interpret an opaque session hint as a valid prefix hash.

CPU verification: six new observer/ledger tests and six replay tests passed locally; seven earlier pure policy/telemetry tests also reran successfully. Updated gateway integration tests have been added but require execution. No GPU measurements or actual eviction changes yet.
