# Physical RTX 3090 acceptance and memory calibration

Run on the actual single-card Linux rig, using an already running, dedicated backend. The scripts do not restart the engine, change VRAM allocation, or import private prompts.

## One-command smoke and full suite

```bash
python3 bench/gpu_acceptance.py --isolated --profile queue-control --output-dir /tmp/ampere-smoke
python3 bench/gpu_acceptance.py --isolated --profile queue-control --full --queue --output-dir /tmp/ampere-full
```

The smoke checks image pixels, short-context retrieval, tool calls and continuation. Full adds the 32k/96k/128k/175k vision + tool ladder, decode probe and session-return benchmark. Queue saturation is opt-in and requires the bounded-admission backend. The suite stops at the first failed gate; no silent skip or retry. It checks backend health, idle state and preemption counter continuity before/after each stage. The generated report and stage logs remain local. The output directory must be new. Review logs before sharing, even for synthetic prompts.

The suite is not the full upstream API compatibility battery; run bench/api_smoke.py separately when appropriate. The gateway currently intentionally rejects n>1 and does not expose all direct vLLM APIs. The runner targets direct vLLM only. Test gateway separately, including actual network disconnects. The full suite can be lengthy; per-stage timeouts are safety bounds, not performance estimates.

## Sample startup and runtime separately

In a terminal before the operator starts the engine:

```bash
python3 bench/gpu_calibration.py --phase cold-boot --seconds 600 --output-dir /tmp/ampere-cold
```

Repeat with warm-boot and a different output directory. The sampler records physical GPU memory, power, temperature, utilization, host MemAvailable, swap and host /dev/shm availability as JSONL. It refuses multiple cards or an unexpected GPU identity. Record the engine boot log and configured cache geometry separately; container /dev/shm limits may differ from host.

The reported peak is a sampled lower bound on total GPU usage. It includes the allocated KV pool. **Do not feed this directly into memory_fit.py as non_kv_peak_bytes.** Derive non-KV and hybrid geometry from engine-native allocator logs and the KV cache seat-budget report. Account for transient vision, speculation, graph capture, and external allocations; don't double count. The planner's linear group model must be validated against observed geometry, or remain unused. No automatic pool changes.

Report a run as physically accepted only after inspecting engine logs and process/container restart counts, confirming actual model/image revision, checking memory margins and repeating the workload. A passed runner is not proof of no restart or no OOM in other workloads. It does not collect engine-level allocator peak counters; the sampling and checkout provenance are intentionally separate from that evidence.
