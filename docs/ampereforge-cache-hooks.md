# Native cache hooks and RAM-tier experiment

Source inspected at vLLM v0.33.0 (the current pin):

| Integration point | Observation / constraint |
| --- | --- |
| [BlockPool](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/block_pool.py#L706-L870) | get_new_blocks consumes free queue, touch removes free block and increments refcount, free_blocks prioritizes uncached blocks and then cached LRU. Never evict active references or manipulate a queue from a gateway. unpin_blocks has reuse callbacks; do not reorder those without proving transfer correctness. |
| [KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/core/kv_cache_manager.py) | get_computed_blocks and allocate_slots coordinate native hybrid cache. Observe there; do not treat independent attention groups as one flat token array. |
| [KV events](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/distributed/kv_events.py) | BlockStored, BlockRemoved and AllBlocksCleared, group index, medium, locality, ownership and optional session ID. A store can also report reuse. Events are not a physical refcount map. |
| [OffloadingManager](https://github.com/vllm-project/vllm/blob/v0.33.0/vllm/v1/kv_offload/base.py#L283-L454) | lookup, prepare_load/store, complete_load/store, request lifecycle, lock. Request completion does not mean transfer completion. Preserve pinning and asynchronous lifetimes. |

## Observe native cache activity, do not change eviction yet

The optional observer reads the native ZMQ event stream and emits only aggregated event/hash-reference counts by cache group and medium. It detects sequence gaps, out-of-order batches and malformed data. It does not expose hashes, raw tokens, salts, raw session IDs or raw events, and it explicitly never claims a complete residency map. A contiguous observed sequence can still have missed startup events.

**Privacy:** the upstream publisher itself sends raw token IDs, cache salts, extra keys and possibly session IDs. Use synthetic fixtures only. Do not bind a TCP publisher, expose a port, enable replay, or turn this on for real work. Use an owned mode-0700 directory visible to both processes in the same local filesystem/container context, with the same user. The publisher buffer can hold raw events; keep it small. No integration with the normal launcher by default.

For a separate native test engine, add the following argument using the launcher’s supported argument mechanism (verify effective argv; shell quoting is deployment dependent):

```text
--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc:///absolute/private-dir/cache.sock","buffer_steps":1,"hwm":128,"max_queue_size":128}'
```

Install the optional observer dependencies in a dedicated venv: pyzmq and msgspec. Once the engine socket exists, in the same local filesystem namespace:

```bash
python3 bench/kv_event_observer.py --socket /absolute/private-dir/cache.sock --seconds 120 --output /tmp/cache-activity.json
```

Run the synthetic session probe concurrently. No event schema or live subscriber has been validated against the physical engine yet. The observer uses the inspected array-like batch and tagged event shape. Small publisher queues can affect scheduling under load: measure overhead separately, and disable event publishing when benchmarking headline throughput.

## Native RAM tier

The existing HyperQwen launcher already supports KV_OFFLOAD_GB and the upstream replay oracle, bench/replay_offload_serve.py. It has a hybrid Mamba/SWA replay-boundary patch. Do not assume host cache bytes scale like GPU cache bytes. Check actual native boot geometry and available shared memory inside the container, host RAM pressure, and pinned transfers. The native oracle requires GPU eviction without overflowing the CPU tier; if sizing is wrong its result is inconclusive.

First pass: keep the current no-offload control, then try a separately configured native offload profile sized to actual available host memory. Do not automatically choose a tier size or force unsupported backend combinations. Use the existing oracle with synthetic corpus and the new session probe:

```bash
python3 bench/session_reuse.py --tag ram-tier --depth 175000 --interference-depth 96000 --gap 10 --offload-evidence --output /tmp/ampere-ram.json
```

The optional per-turn transfer evidence prefers the native flat counters over the legacy direction-labelled aliases to avoid double counting. Deltas require matching counter family/labels, no decreases, and valid samples. Missing counters or resets become null, never zero. A positive CPU-to-GPU delta on return is direct evidence of transfer activity during the interval, but does not prove which request or prefix was restored; isolate all traffic, compare retrieval correctness, cached input, cold/return TTFT, and native oracle result. For true offload benefit compare against the same no-offload workload with identical model and actual token depth. Capture host RAM and swap pressure throughout.

## Next implementation decision

Only after a baseline: prototype cost-aware victim ranking inside the engine's free-block or native offload-manager policy, preserving active references, unpin reuse watchers, group alignment, checkpoint reachability and namespace isolation. Start with offline shadow scoring; do not change the default eviction order until native tests validate it. Adaptive scheduling should use actual cache benefit and queue aging rather than guessing from client session labels. No eviction mutation or actual CPU-tier run in this commit.
