# One RTX 3090: serving control plane and optimization backlog

Status: opt-in, not GPU validated. Target test rig has exactly one RTX 3090 (24 GiB); no second accelerator dependency. The model must retain vision, tool calls and >=175000 actual input within 196608 total tokens. Safety and end-to-end goodput take precedence over throughput.

## ADR: native scheduler before a proxy

The pinned vLLM 0.33.0 already implements continuous batching, token-based scheduling, full input reservation, preemption/recompute, per-engine active sequence limits and API-server backlog limits. Use its scheduler as the sole allocator. Do not equate NVML free VRAM with free logical KV blocks: the pool is preallocated; hybrid recurrent state, drafter and image/activation scratch have different resource requirements. A request may fit logical capacity but still OOM from a kernel, graph, external GPU allocation or unexpected scratch peak.

Native profile: [3090-agent-vision-queue.env.example](../profiles/3090-agent-vision-queue.env.example).
- One active sequence (MAX_SEQS=1), four total in-flight (including running), max 400000 tokens in prefill backlog. This is a conservative initial choice, not a measured optimum. A large request waits in native queue if busy; overflow returns HTTP 503; do not retry indefinitely.
- Full prompt length reservation is explicit, already true by default in vLLM 0.33.0. The output grows later; this is NOT a hard output-token reservation. Enforce total context per request in the engine, and use sensible client output bounds.
- Queue token accounting is deliberately conservative until prefill completes, including cache hits not yet known at the API boundary. Do not try to subtract estimated cache hits at admission.
- No nonzero watermark in this profile: first validate 175k, then experiment with 0.02 and 0.05 as separate arms; a watermark can prevent a near-capacity request from being scheduled. This is logical cache headroom, not CUDA scratch headroom. Keep max context and pinned KV pool unchanged while measuring; verify largest supported input actually progresses.
- A later arm can keep MAX_SEQS=2 while setting --max-num-active-seqs 1; compare graph and buffer costs against MAX_SEQS=1. Increase active seats only with measured resident budgets, short prompts and no preemptions. No assumption that 2 x 175k can coexist.
- The API-server queue caps are not body-size limits and do not protect all preprocessing costs. Expose only on loopback/private authenticated interface; use body/media limits at a future gateway. Do not publish raw /metrics or request data.
- Do not retry after any partial SSE output. Use bounded exponential backoff+jitter for pre-admission 503, only when safe for the client. Never execute duplicated tool calls.

## Reproduce

On the isolated single-3090 test rig, with no other GPU workload, select the queue profile in a dedicated checkout, preserve existing credentials securely, and start the normal single-user service. The version must be the pinned vLLM 0.33.0 build; verify effective command flags in server logs. Use the existing runbooks for reproducible image selection, health, and API key. Keep upstream defaults unchanged. Run the existing short smoke tests first.

```sh
cp profiles/3090-agent-vision-queue.env.example .env
make keygen
docker compose --profile single up -d
make doctor
python3 bench/queue_pressure.py --depth 32000 --clients 6 --output /tmp/hq-queue-short.json
python3 bench/queue_pressure.py --depth 175000 --clients 6 --output /tmp/hq-queue-long.json
```

The latter deliberately exercises queue saturation, not GPU concurrency. Run only on a dedicated test instance. The probe requires observed waiting, at least one 503 and successful generation, no unexpected errors or preemption increments, idle recovery and a successful post-burst request. A missing metric or insufficient overlap is inconclusive, not a pass. It does not force an OOM, prove cancellation, or test all image combinations. Repeat combined vision/tools with the existing agent ladder separately. Record process/container restart count, GPU UUID and NVML telemetry outside the probe; health alone does not prove no restart.

## Next: external admission gateway (not implemented)

Avoid a second GPU scheduler. Implement only policy and visibility that the engine lacks:
1. Bounded HTTP request bytes, number/size of images, request deadlines, per-client/agent quotas, in-flight body memory budget. No remote media fetch unless explicitly allowed; never log source code, tool args or image bodies. Authenticate clients; keep backend inaccessible to them directly.
2. FIFO first, then weighted fair queuing with aging so a long request is not starved. Separate interactive vs background; admission is non-preemptive at first. Bound both queued jobs and byte budget. Expire jobs before dispatch; release permits on disconnect, timeout, errors and normal stream completion.
3. For precise estimates, use the same chat template, tools, images and tokenizer as the engine. vLLM 0.33.0 offers /v1/chat/completions/render (includes processed multimodal payload); measure CPU/RAM overhead, avoid double-rendering and do not trust unverified client-supplied counts. Avoid optimistic cache credits. Reserve requested output + draft lookahead in a calibrated policy; no inference from global free VRAM.
4. Use engine metrics (/health, /metrics) and NVML as distinct signals: running/waiting, KV blocks, preemptions, cache hit tokens, queue time, TTFT, ITL, GPU memory/power, host RSS and restart count. Use stale metrics as unknown, not zero. Require explicit engine health and bounded status. Do not automatically replay a partial stream or change model weights/context after failure.
5. For true GPU memory failures, fail closed; circuit breaker on repeated errors, cooldown/readiness and operator-visible reason. Restart only a failed engine after confirming it is unhealthy; never clear cache or kill healthy active requests just to free VRAM. A single-card gateway cannot guarantee an OOM never occurs.

## Optimization inventory

| Layer | Experiment | Priority / guardrail |
|---|---|---|
| Request envelope | exact rendered token count, output reserve, image count/pixels/bytes | P0; preserve 175k input, no silent truncation |
| Native queue | in-flight count, queued prefill token budget, FCFS | P0; this profile |
| Observability | queue wait, p95 TTFT/ITL, decode, goodput, preemptions, errors, VRAM and host memory | P0; queue pressure probe |
| Kernel | KVarN FP16 dequant and profile Nsight; investigate split-K, shared reads, recurrent replay | P1; existing isolated FP16 arm; shared verify known unsafe |
| Memory | EMBED_UVA, CPU vision offload, fixed pool vs GPU scratch margin | P1; one change per arm; pinned pool does not expand automatically |
| Prefill | INT8_ACT and PREFILL_ATTN (separate arms), chunked prefill / max-num-batched-tokens | P1; verify logprob/quality, avoid overriding scheduler geometry without testing |
| Prefix | stable system/tool schemas, append-only context, cached image preprocessing, hybrid state checkpoints | P1; measure actual cached tokens and TTFT, no fake cache-hit estimates |
| Scheduling | 1 vs 2 active seats, watermark 0/0.02/0.05, fair deadline-aware gateway | P2; long-context and vision admission first |
| Speculation | MTP vs DFlash2 vs off, acceptance per workload; no dynamic K with huge+prefix | P2; correctness residue tests; no unsafe FULL override |
| Context engineering | agent-controlled compaction, bounded logs, retrieve relevant files, artifact references | P2; explicit user/client policy, no silent summarization of requests |
| CPU RAM | processor cache size, host RAM pressure, KV offload tiers, PCIe bandwidth, retained checkpoints | P2; check hybrid replay correctness; separate cold/warm |
| Runtime | CUDA graph sizes, allocator fragmentation, torch.compile warmup/cache, CPU scheduling, driver and power cap | P2; measure isolated, no forced cache clearing |
| Advanced | mixed precision KV, sparse attention, alternative weights, fused decode and verify | P3; quality gates before porting other engines |
| Deployment | one server process, immutable image/model revision, health and readiness, bounded queues and retries | P0; no competing GPU jobs |

External implementations to study (not dependencies): [vLLM 0.33.0 scheduler](https://docs.vllm.ai/en/v0.33.0/api/vllm/config/scheduler/), [pinned CLI](https://docs.vllm.ai/en/v0.33.0/cli/serve/), [metrics](https://docs.vllm.ai/en/v0.33.0/usage/metrics/), [optimization](https://docs.vllm.ai/en/v0.33.0/configuration/optimization/), [renderer](https://docs.vllm.ai/en/v0.33.0/serving/online_serving/renderer/), [SGLang scheduling](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx), [llm-d flow control](https://github.com/llm-d/llm-d/blob/main/guides/flow-control/tuning.md), [Dynamo KV routing](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing), [Sarathi-Serve](https://arxiv.org/abs/2403.02310). Cluster routing and prefill/decode disaggregation are not sensible defaults on one card. Study principles rather than installing Kubernetes or duplicating model weights.

## Acceptance

No OOM/restart in monitored bursts and soak, explicit overload response, native queue observed, recovery after drain, no hidden context truncation, preemption rate measured. Test concurrent text and vision separately and mixed after baseline. Require actual 175k image/tool continuation and meaningful task quality; measure p95/p99 queue wait and end-to-end task completion, not just tokens/s. Any performance or stability claim requires target GPU evidence.
