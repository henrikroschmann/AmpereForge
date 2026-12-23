# AmpereForge

<!-- Current engine version badge is maintained by scripts/pin-bump.py. -->
<a href="https://github.com/vllm-project/vllm"><img alt="vLLM 0.33.0" src="https://img.shields.io/badge/vLLM-0.33.0-5C3EE8"></a>

**Local inference for long-running AI agents on a single consumer GPU.**

AmpereForge is an experimental inference appliance built on [HyperQwen](https://github.com/syv-ai/HyperQwen). Its initial hardware target is exactly **one RTX 3090 (24 GiB VRAM)**. The goal is reliable agentic coding with Qwen3.8-27B, at least 175,000 real input tokens inside a 196,608-token context, vision, streaming and tool calling. Longer contexts and faster execution are research goals, not established results.

## What makes this fork different

- **Inference:** inherit HyperQwen's patched vLLM, DFlash2/MTP, KVarN, vision offload and hybrid prefix reuse. Benchmark changes with real filled contexts rather than short-prompt headlines.
- **Serving:** bounded admission, request deadlines, backpressure and a single-engine queue. vLLM remains the only GPU/KV scheduler.
- **Control plane:** an optional local gateway and Kanban-style lifecycle board, authenticated queue metadata and engine metrics, queued cancellation. No model requests are persisted by the gateway.
- **Evidence:** synthetic long-context multimodal/tool-call probes, decode measurements and controlled optimization profiles. Preserve exact model and runtime provenance.
- **Semantic context:** explicit harness-side checkpoints and recoverable evidence, with full-history versus compacted-history experiments. No transparent rewriting of client requests.
- **Research:** upstream vLLM migration, session-aware cache retention, memory fitting, quantized attention and speculative verification.

## Project status

| Capability | Status |
| --- | --- |
| HyperQwen engine / upstream deployment | Inherited |
| 196K vision and tools profile | Configured, GPU acceptance pending |
| Native bounded admission profile | Configured, GPU acceptance pending |
| Optional gateway + queue board | Prototype; four CPU/mock tests passed locally |
| FP16 KV dequant and embedding offload | Separate experimental profiles |
| Session-affinity scheduling, strict token budget, drain guard and GPU telemetry | Opt-in prototypes; pure unit tests passed, integration/GPU pending |
| Session usage ledger and offline cache-policy replay | Prototype; unit tests passed, live engine pending |
| Read-only engine capability discovery and offline calibrated memory fitting | Experimental; tests added, calibration pending |
| Physical GPU calibration and unified acceptance runner | Implemented; physical run pending |
| Native KV-event activity and CPU-tier transfer evidence | Read-only experimental instrumentation; native validation pending |
| Forge Context semantic memory | Experimental library: structured tool-event ledger, indexed evidence, selective notes and cost-aware compaction; GPU validation pending |
| Actual session-cache retention and adaptive memory fitting | Research, not implemented |
| vLLM 0.34 migration | Patch inventory and exact application check prepared; pin unchanged |

## Quickstart

Use a dedicated checkout on Linux with Docker and NVIDIA Container Toolkit. Make sure the RTX 3090 is not running another inference workload. Review the [original HyperQwen README](README.upstream.md) for engine requirements, downloads, model preparation and build details.

```bash
git clone https://github.com/henrikroschmann/AmpereForge.git
cd AmpereForge
cp profiles/3090-agent-vision-queue.env.example .env
make keygen
docker compose --profile single up -d
make doctor
```

Record the server revision and image digest; the upstream compose may pull a prebuilt upstream image. Keep the existing deployment intact. Start the optional host-side gateway only after the backend is healthy: see [gateway guide](docs/ampereforge-gateway.md). The engine stays on port 18020 and the gateway on 18021, both loopback by default. Configure clients for the gateway's OpenAI-compatible chat endpoint. No cloud API or second GPU is required by this design.

## Engineering documents

| Document | Purpose |
| --- | --- |
| [Inference research](docs/3090-inference-research.md) | Competing engines and reproducible optimization candidates |
| [Frontier radar](docs/ampereforge-frontier.md) | Recent work, session caching and migration plan |
| [Agent and vision acceptance](docs/3090-agent-vision.md) | Target workload and correctness gates |
| [Benchmark ladder](docs/3090-agent-ladder.md) | Real input-depth, tool and vision tests |
| [Controlled experiments](docs/3090-optimization-experiments.md) | FP16 dequant and embedding UVA |
| [Serving control plane](docs/3090-serving-control-plane.md) | Native scheduler and optimization backlog |
| [Gateway guide](docs/ampereforge-gateway.md) | Optional request board and admission policies |
| [vLLM migration audit](docs/vllm-034-migration.md) | Ordered patch audit and migration gates |
| [Session reuse](docs/ampereforge-session-reuse.md) | Measure warm return and interference on the physical card |
| [Forge Memory](docs/ampereforge-memory.md) | Observed usage and cost-aware cache-policy experiments |
| [Forge Engine](docs/ampereforge-engine.md) | Capability discovery and calibrated memory fitting |
| [GPU acceptance](docs/ampereforge-gpu-acceptance.md) | Single-card smoke/full suite and telemetry capture |
| [Native cache hooks](docs/ampereforge-cache-hooks.md) | Cache events and host-tier experiment |
| [Forge Context](docs/forge-context.md) | Explicit semantic checkpoints, evidence retrieval and compaction benchmark |

## Design principles

One engine owns device memory. Never guess capacity from NVML alone, silently truncate user prompts, automatically retry a partial stream or report benchmark estimates as measured results. Keep upstream defaults intact until an isolated experiment wins on the actual RTX 3090 workload.

## Attribution and licence

AmpereForge is a fork of [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen), retaining the original Apache-2.0 licence, copyright notices, model and dependency attribution. The upstream README is preserved byte-for-byte at [README.upstream.md](README.upstream.md). Model weights and third-party components have their own terms. No affiliation with NVIDIA, Qwen or upstream HyperQwen is implied.
