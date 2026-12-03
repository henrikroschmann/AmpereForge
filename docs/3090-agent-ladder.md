# Agent-context ladder

The new test extends the existing short vision and API smoke tests. It uses synthetic repository text, three randomized facts at different depths and a synthetic color-panel PNG, plus an actual auto tool call and tool-result continuation. /tokenize calibrates document length; server-reported prompt usage is authoritative. The test intentionally fails rather than extrapolating if the actual input is outside target..target+4096. It is an API correctness probe, not a general coding-quality benchmark.

Run on the target Linux host against a dedicated HyperQwen instance. Start the experimental profile from [3090 agent vision](3090-agent-vision.md). Set VLLM_API and OPENAI_API_KEY or VLLM_API_KEY as documented by bench/harness.py (the latter can also read api_key.txt). Do not point the harness at a third-party hosted API.

```sh
python3 -m unittest discover -s bench -p test_agent_context_ladder.py
python3 bench/agent_context_ladder.py --tag dflash2-huge-vision --depths 32000 96000 128000 175000 --repeat 2 --output /tmp/hq-vision.json
```

For a text-only control, restart the same profile with VISION=0, then run with --text-only and a separate report/tag. Use different seed values for independent cold trials; keep seeds identical across different server profiles. Cold is attempted via a unique early session identifier; check cache metrics rather than assuming a miss. Follow-up deliberately repeats prior messages. Compare cache hits and TTFT, not just decode.

For a quick validation, start with --depths 1000 --repeat 1. This test requires the vLLM tokenizer and streaming usage API; other engines may need an adapter. It checks correct auto tool-call parsing and exact continuation, not actual external tool execution. Approximate decode rate includes all generated tokens, divided by first-to-last nonempty output-frame time; small outputs can make it noisy. Null cache metrics are unavailable, not zero. Counter differences assume no other workloads. GPU telemetry and process liveness still need external capture (e.g. nvidia-smi and server logs). No results are committed by default; review reports before publishing them.

## Next step

Run text/vision controls, then one-variable EMBED_UVA and KVARN_FP16_DEQUANT experiments as described in [research](3090-inference-research.md). Do not change upstream default settings until the acceptance gates pass.
