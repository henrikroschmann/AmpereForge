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
- Four live requests including receiving/queued/dispatching/running by default; one active generation. FIFO after request body receipt, up to 300s waiting, 30s body intake, 8 MiB individual body, 100 recent terminal metadata records in memory. Transient request buffers and JSON parsing require additional RAM; the byte limit is not a host RSS guarantee.
- Original JSON forwarded unchanged; no silent truncation, summarization, automatic retries or tool execution. Exact context and output limits remain the backend's responsibility.
- Text and inline PNG/JPEG/WebP content parts; remote image URLs and other media types rejected. Native processor enforces actual image geometry and context constraints; the gateway does not decode or inspect pixels.
- The optional X-Ampere-Session header is HMAC-pseudonymized for display. It does NOT control cache retention, cache affinity or request priority yet. Keep one worker; multiple processes would bypass local limits.
- Queued jobs can be cancelled via the board; active requests are not administratively preempted. Closing an upstream stream should propagate cancellation to vLLM, but real disconnect/abort latency and backend slot release are not GPU-validated. No assumption that closing HTTP instantly frees KV blocks.
- Before dispatch, check engine health. Native 503 and other backend HTTP statuses pass through. The prototype's own errors use FastAPI detail responses, not full OpenAI error envelopes. HTTP headers may be delayed while queued, so align client timeouts; no queued SSE heartbeat yet.
- Board completed means transport completion (SSE DONE for streaming), not semantic correctness. Board metrics come from an allowlist of vLLM counters and gauges; unknown is null. Do not equate KV occupancy with physical VRAM.
- Trusted single-operator deployment only. All clients with the shared gateway key can view metadata and cancel queued jobs. Separate admin key, per-agent quotas, robust request-level tracing, a circuit breaker and active cancellation are follow-up work. Do not use this as a multi-tenant/public gateway. No prompt or response content is stored in the gateway's history; engine and infrastructure logs must be independently reviewed for privacy.

## Verification

```bash
cd gateway
../.gateway-venv/bin/python -m unittest -v test_server
```

Four local CPU/mock-backend tests passed at development time. These check FIFO/capacity, board-level queued cancellation, authentication/body/media limits, SSE transport and redaction, and 503 saturation. The source and test Git blob hashes were checked against the locally tested versions. They do not prove actual network disconnect behavior, complete API compatibility, real engine telemetry, GPU memory safety or throughput. Before enabling for daily work, run the agent ladder through the direct engine, run native queue pressure, then repeat representative OpenCode streaming/tool/vision requests through the gateway and test real disconnects and queue expiry. Compare direct versus gateway latency.

## Configuration

AMPERE_BACKEND (default http://127.0.0.1:18020; numeric loopback only), AMPERE_GATEWAY_KEY (required), VLLM_API_KEY (required), AMPERE_CAPACITY (4), AMPERE_MAX_BODY (8388608), AMPERE_QUEUE_TIMEOUT (300 seconds). No automatic retry or restart. The 1800s upstream timeout is a response-header deadline and per-read timeout, not a hard full-stream duration limit.
