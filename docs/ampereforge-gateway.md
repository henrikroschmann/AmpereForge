# AmpereForge gateway (experimental)

Run the optional gateway **on the Linux host** alongside the healthy authenticated loopback vLLM backend. It is not a GPU allocator, not a second model server and not a full OpenAI API implementation. It serializes generation requests; keep the native bounded-admission profile as a second line of protection.

## Run

Python 3.11+ is required. Install dependencies in a dedicated venv:

```bash
python3 -m venv .gateway-venv
.gateway-venv/bin/pip install -r gateway/requirements.txt
# Export the actual backend key securely, for example read the generated api_key.txt
# if that is where the engine's active key was stored. Never commit either key.
export VLLM_API_KEY="$(cat api_key.txt)"
export AMPERE_GATEWAY_KEY="$(openssl rand -hex 32)"
.gateway-venv/bin/python -m uvicorn gateway.server:from_env --factory --host 127.0.0.1 --port 18021 --workers 1
```

If the backend key resides in .env or your secret store instead, export that exact key; do not generate a different backend key. Use the gateway key in OpenCode or any compatible client; use http://127.0.0.1:18021/v1 as its base URL. Open http://127.0.0.1:18021/ and enter the gateway key to view the board. For a remote machine, tunnel the loopback port securely (e.g. SSH); do not expose raw HTTP on a public network.

## Contract

- Chat completions (stream and non-stream) and model listing. Health and authenticated queue/engine metadata. No other OpenAI endpoints supported yet.
- Four live requests including receiving/queued/dispatching/running by default; one active generation. FIFO after request body receipt by default, up to 300s waiting, 30s body intake, 8 MiB individual body, 100 recent terminal metadata records in memory. Transient request buffers and JSON parsing require additional RAM; the byte limit is not a host RSS guarantee.
- Original JSON forwarded unchanged; no silent truncation, summarization, automatic retries or tool execution. Exact context and output limits remain the backend's responsibility; optional strict rendered-context validation adds a conservative front-end check.
- Text and inline PNG/JPEG/WebP content parts; remote image URLs and other media types rejected. Native processor enforces actual image geometry and context constraints; the gateway does not decode or inspect pixels.
- The optional X-Ampere-Session header is HMAC-pseudonymized for display. With optional affinity policy it can influence bounded queue ordering; it does not prove a cache hit, pin a prefix, or control engine cache eviction. Keep one worker; multiple processes would bypass local limits.
- Queued jobs can be cancelled via the board; active requests are not administratively preempted. Closing an upstream stream should propagate cancellation to vLLM, but real disconnect/abort latency and backend slot release are not GPU-validated. No assumption that closing HTTP instantly frees KV blocks.
- Before dispatch, check engine health. Native 503 and other backend HTTP statuses pass through. The prototype's own errors use FastAPI detail responses, not full OpenAI error envelopes. HTTP headers may be delayed while queued, so align client timeouts; no queued SSE heartbeat yet.
- Board completed means transport completion (SSE DONE for streaming), not semantic correctness. Board metrics come from an allowlist of vLLM counters and gauges; unknown is null. Do not equate KV occupancy with physical VRAM.
- Trusted single-operator deployment only. All clients with the shared gateway key can view metadata and cancel queued jobs. Separate admin key, per-agent quotas, robust request-level tracing, a circuit breaker and active cancellation are follow-up work. Do not use this as a multi-tenant/public gateway. No prompt or response content is stored in the gateway's history; engine and infrastructure logs must be independently reviewed for privacy.

## Verification

```bash
.gateway-venv/bin/python -m unittest discover -s gateway -p 'test_*.py' -v
```

The original four CPU/mock tests passed on the earlier gateway revision. Seven new pure-policy and telemetry parser tests passed on this revision, with Git blob hashes matching the locally tested files. The updated gateway and new ASGI integration tests have been added but not executed on this revision. They do not prove actual network disconnect behavior, complete API compatibility, real engine telemetry, GPU memory safety or throughput. Before enabling for daily work, run the agent ladder through the direct engine, run native queue pressure, then repeat representative OpenCode streaming/tool/vision requests through the gateway and test real disconnects and queue expiry. Compare direct versus gateway latency.

## Configuration

AMPERE_BACKEND (default http://127.0.0.1:18020; numeric loopback only), AMPERE_GATEWAY_KEY (required), VLLM_API_KEY (required), AMPERE_CAPACITY (4), AMPERE_MAX_BODY (8388608), AMPERE_QUEUE_TIMEOUT (300 seconds). No automatic retry or restart. The 1800s upstream timeout is a response-header deadline and per-read timeout, not a hard full-stream duration limit.

## Experimental scheduling and admission options

Set these environment variables on the gateway process, one arm at a time; all behavior-changing policies remain off by default.

| Setting | Default | Effect |
| --- | --- | --- |
| AMPERE_POLICY | fifo | Set affinity to prefer the most recently completed session in a bounded queue window |
| AMPERE_AFFINITY_WINDOW | 3 | Maximum queue entries inspected |
| AMPERE_MAX_OVERTAKES | 1 | Each older job can be bypassed at most this many times |
| AMPERE_AFFINITY_MAX_WAIT | 15 | Seconds after which an older waiting job cannot be bypassed; not a hard completion SLO |
| AMPERE_SESSION_LIMIT | 0 | Optional live request count per supplied session; 0 disables, caller can change its ID, not an auth quota |
| AMPERE_PREFLIGHT | 0 | Set 1 for strict rendered context checks |
| AMPERE_MAX_CONTEXT | 196608 | Operator-configured total context; match actual backend launch limit |
| AMPERE_LOOKAHEAD | 8 | Extra policy reserve, not actual GPU allocation |
| AMPERE_IDLE_TIMEOUT | 0 | Set e.g. 10 for opt-in drain guard before dispatch |
| AMPERE_GPU_TELEMETRY | 0 | Set 1 to sample host nvidia-smi, cached for two seconds |

Affinity only reorders queued jobs, never interrupts active generation. It uses opaque HMAC session identifiers and the last successfully completed transport; it cannot tell whether prompts share a token prefix or whether cache blocks remain resident. A protected older job is never jumped. Cancelled waiting jobs retain their admission seat until their handler releases its body. The board now shows held input bytes and overtakes, not actual host RSS.

Strict preflight requires the backend to expose the vLLM 0.33 renderer using --enable-scale-out (append to EXTRA_ARGS in the dedicated engine profile; keep native auth, private binding and queue limits). It sends the original request to /v1/chat/completions/render after reaching the dispatch seat, checks the count of returned token IDs plus explicit positive max_tokens/max_completion_tokens and lookahead against the configured total context, and forwards the original request unchanged if valid. It refuses explicit truncation, conflicting or missing output caps, oversized serialized render responses (32 MiB), and unavailable renderer. This is a conservative context check, not a byte-accurate VRAM reservation. Rendering twice can cost CPU/RAM and vision preprocessing; evaluate against default mode before enabling broadly. See [vLLM renderer](https://docs.vllm.ai/en/v0.33.0/serving/online_serving/renderer/).

Drain guard requires two consecutive zero samples of native running and waiting gauges. Missing, invalid or busy telemetry is not considered idle; the request receives 503 if drain cannot be confirmed by its deadline. This reduces risk from delayed cancellation, but is a sampled observation, not an atomic scheduler reservation. Backend access must be exclusive to gateway clients for the guard to be meaningful. It never uses physical free VRAM as admission capacity.

GPU telemetry uses a fixed nvidia-smi query without shell interpolation, with single-flight sampling and a two-second timeout. Unknown or unsupported values are null. It is read-only and not used to make allocation decisions.

Run gateway unit and integration tests from repo root before real GPU acceptance. The agent ladder currently uses direct backend /tokenize and /metrics endpoints; do not point that unmodified harness at the gateway expecting those routes to work.

## Session usage accounting

The gateway now exposes authenticated `/admin/sessions` and displays observed backend usage on the board. Request final stream usage with `stream_options.include_usage=true`; missing cache counts remain unknown. Up to 128 session metadata entries are retained in memory, not prompts, responses or KV tensors. Error SSE frames are not counted as completed even if followed by DONE. See [Forge Memory](ampereforge-memory.md) for parsing limits, privacy boundaries and the offline cache-policy experiment. The latest observer/ledger and replay tests passed locally; the updated ASGI integration suite and live engine tests remain pending.
