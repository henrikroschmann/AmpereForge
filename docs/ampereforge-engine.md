# Forge Engine and calibrated memory fitting

This revision adds a read-only capability contract and an offline memory-fit planner. It does not change the pinned vLLM runtime, GPU allocations, or the default queue.

## Capability discovery

Authenticated GET /admin/capabilities probes /health, /v1/models and /metrics with bounded bodies and timeouts. Native vLLM queue gauges identify a compatible telemetry surface, not an engine version. Missing or unavailable evidence remains null. Vision, tools, renderer, host cache and eviction support remain unknown until explicitly tested. Never infer a feature from a model name. This is the first adapter boundary, not a fully replaceable engine implementation.

## Memory fit

Run:

```bash
python3 bench/memory_fit.py /path/to/calibration.json
```

Required integer byte/token fields:
- total_bytes: physical capacity reported by the target card.
- external_peak_bytes: maximum unrelated GPU allocation during the experiment.
- non_kv_peak_bytes: measured weights, graphs, activation/vision scratch and fixed recurrent/drafter state, excluding the cache pool.
- safety_reserve_bytes: explicit additional margin.
- logical_group_bytes and logical_group_tokens: measured aggregate allocation geometry for the exact hybrid KVarN/drafter configuration. Do not derive from an ordinary attention formula; if a linear group model is not validated, do not use this planner.
- max_context_tokens, target_input_tokens, output_tokens, lookahead_tokens.

Calibrate in a dedicated cold and warm run, with vision and speculation enabled, using engine memory diagnostics and NVML. Avoid double-counting cache or external allocations. Measure worst-case transient memory rather than subtracting idle VRAM from total. Validate the candidate pool using short smoke, actual 175k multimodal tools, cancellation, prefill/decode, and a soak. A fit estimate is not admission permission and does not guarantee no OOM. No automatic changes are applied.

For the next phase compare native extensible cache on vLLM 0.34 against the pinned pool. Record the exact model digest, engine commit, driver, KV format, graph settings and calibration data. Use a separate environment for each.

New tests are in CPU CI; actual CI results and physical calibration are required before promotion.
