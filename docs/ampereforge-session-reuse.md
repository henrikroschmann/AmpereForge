# Session reuse and interference probe

The sequential probe measures whether a long append-only session remains cheap to resume after an independent session. It does not test scheduling priority or imply any cache reservation. Its phases are A cold, A warm, B interference, A return after an optional tool-like idle delay. Each phase retrieves a seeded fact to check that the correct session context is used. It checks server-reported input count, output, finish and cached_tokens when available. Run with only the target GPU and no other work.

Direct backend (VLLM_API defaults to localhost:18020; use the actual backend key):

```bash
python3 bench/session_reuse.py --tag direct --depth 175000 --interference-depth 32000 --gap 10 --output /tmp/ampere-direct.json
```

Gateway mode keeps VLLM_API and backend key for model listing/tokenization, but uses gateway for chat only. With the gateway running and its separate key exported:

```bash
AMPERE_TEST_API=http://127.0.0.1:18021 python3 bench/session_reuse.py --tag gateway --depth 175000 --interference-depth 32000 --gap 10 --output /tmp/ampere-gateway.json
```

Use a 1k smoke first. Compare 1s/10s/60s gaps and 32k/96k/175k interference. Each run uses a unique early session prefix to discourage carryover; verify actual cached-token counts rather than assuming cold/warm. Record profile and GPU telemetry separately. The document is synthetic, text only and generated output is never executed. This probe cannot establish real tool/vision accuracy; use the multimodal ladder separately against the direct backend. For actual affinity evaluation, use simultaneous queued sessions and compare FIFO vs bounded affinity while recording overtakes, wait time, cache-hit counts and end-to-end completion. This sequential probe supplies the cache-retention baseline first.

No real engine tests have run yet.
