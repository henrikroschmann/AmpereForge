# RTX 3090 long-context agent + vision workstream

Status: experimental, not yet GPU-validated. Upstream baseline: 3d6c9543292efc17372b824071ef8d9f33366b21.

## Objective

Serve Qwen3.8-27B on one RTX 3090 (24 GiB), with a 196,608-token total context budget and at least 175,000 input tokens including system instructions, tool history and image tokens. Preserve room for generation. Support image understanding, streaming and correct tool calls without silent corruption. Prefer correctness and actual task completion time over short-prompt decode throughput.

## First experiment

Use a dedicated checkout with Docker and NVIDIA Container Toolkit. Stop other inference workloads on the target GPU before starting. Ensure the container sees only the intended GPU; inspect GPU UUIDs and the Compose GPU mapping before starting, particularly on mixed-GPU hosts. Keep the existing deployment intact.

```sh
cp profiles/3090-agent-vision.env.example .env
make keygen
docker compose --profile single up -d
make doctor
```

The example is intentionally single-request, DFlash2 with 7 drafts, KVarN huge context, hybrid prefix caching, Qwen tool parser and CPU-offloaded vision tower. This combination has not been validated on the target card. Do not silently shrink context or disable vision to pass a test. Keep API loopback-only unless an authenticated private endpoint is explicitly configured. Never commit secrets or private source code.

## Acceptance matrix

Run with synthetic or public fixtures; measure text-only control with VISION=0, then vision enabled. Compare DFlash2 and MTP where each supports the requested context; include the existing llama.cpp deployment as a reference when practical. Restart between profiles; keep model revision, power limit, sampling, output limit and prompt fixtures recorded.

| Input tokens (actual, including template) | Cases |
| --- | --- |
| 32,000 | text, image, tool call, cached follow-up |
| 96,000 | text, image, tool call, cached follow-up |
| 128,000 | text, image, tool call, cached follow-up |
| 175,000 | text, image, tool call, cached follow-up |
| near 196,608 | boundary: input + output must fit, including image and lookahead |

Record actual token counts, cold and cached TTFT, decode and end-to-end throughput, peak VRAM, host RSS, preemptions, cache hit metrics, output correctness, tool schema validity, finish reason and process exit status. Report unsupported and failed cases explicitly rather than excluding them. Capture GPU UUID, driver, runtime, commit and model digest. No fabricated performance targets.

## Gates

- Run upstream vision smoke test (bench/vision_smoke.py), API smoke and verify.sh according to upstream docs.
- At each supported depth, distinguish two synthetic images with different pixel content, retrieve randomized facts from multiple prompt positions, and perform a schema-validated tool call followed by tool-result continuation. Include streaming and non-streaming cases.
- At 175k, pass the combined image + tool-call + cached-follow-up scenario repeatedly without OOM, malformed calls, unexpected truncation or restart. Validate the server's actual configured max length; distinguish total context from input capacity.
- Test prefix-cache correctness with distinct images and prompts, repeat identical prompts, and use upstream residue checks where applicable. A needle pass alone does not establish reasoning quality.
- Compare complete coding tasks with a fixed test suite; do not claim a speed win from decode-only numbers.
- If the combination fails, isolate vision, speculative decoding, cache format and residency separately before changing kernels. No modifications to upstream defaults until measured.

## Next implementation

Add reproducible benchmark fixtures and a machine-readable report, then collect a native Linux GPU baseline. Only then optimize the dominant bottleneck. Track patches independently so upstream fixes remain easy to merge.

References: [single-user options](../single-user/README.md), [long context](long-context.md), [quality](quality.md), [quickstart](quickstart.md).
