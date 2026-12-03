# AmpereForge research frontier — 2026-12-03

This document extends the [initial research matrix](3090-inference-research.md) and [control-plane backlog](3090-serving-control-plane.md). All external performance figures are project-reported, not measured on our RTX 3090. No external kernels copied; check implementation and model licences before adopting code.

## P0: upstream migration track (separate branch; current runtime stays pinned)

[vLLM 0.34.0 release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), published 2026-11-16, is the strongest near-term lead. Extensible KV cache is now default and sizes from post-warmup memory, with fragmentation headroom. It removes ModelRunner V1. Review native ReplaySSM (#65033), cache-aware admission (#54625), int32 prompt buffers (#62702), allocation CPU overhead (#65831), cancel/arrival while executing (#65466), separate graph sizes (#63406), DFlash graph fixes (#64059), multimodal prefix split fix (#65271), suffix decoding (#60339), and adaptive verification (#65175/#63421). These are not verified on sm86 or this patched model.

Migration method: enumerate patches and dependencies from the pinned repository, classify each as native/obsolete/port/blocked, validate with upstream patch and residue tests, then run text, vision and tool calling at short depth before 96k/175k. Compare fixed KV_MEM control with extensible sizing in separate arms; do not assume automatic fitting works with KVarN or pinned pools. Check allocator peaks, graph replay, prefix reuse, logprobs and cancellation, not only boot. ModelRunner V1 removal may invalidate launcher or patch logic. Keep a reproducible 0.33 control. No bump in this commit.

## P1: competing implementations

| Source | Investigate | Adoption gate |
| --- | --- | --- |
| [tqLLM release history](https://tqllm.com/releases), [performance](https://tqllm.com/performance) | Automatic memory fitting, trellis-coded cache, host TqCache, request monitor, QSA; reported ~140 t/s at 256k with TQ4_L and tq3 KV | Reproduce exact prompt, weights, reasoning, vision and tools; compare task completion |
| [OpenJet](https://github.com/L-Forster/open-jet), [benchmarks](https://www.openjet.dev/benchmarks) | Hardware provisioning, slot/session ownership, bounded context, exact prefix reuse and lifecycle controls, mixed cache formats | Do not assume its GGUF kernels or agent-specific compression are portable |
| [NInfer upstream](https://github.com/Don-Chad/ninfer-3090), [community branch releases](https://github.com/ashalliants/ninfer-3090/releases) | Host RAM tier auto sizing, retain long conversations under pressure, cache admission, recurrent replay | Verify provenance and exact hardware; stress host-memory saturation and long-session return |
| [QEngine](https://github.com/bpx03/QEngine) | CUDA low-bit GEMV, fusion, quality checks | Do not compare multi-GPU headline figures with one card |
| [llamAmpere](https://github.com/JakeATX/llamAmpere/blob/main/QWEN_AMPERE.md) | Ampere-tuned MTP, SJ-KVaRN compressed caches and sparse attention | Compare at actual depth with same vision/tool task and quantized cache quality |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [EXL3 DFlash2 experiment](https://github.com/r0b0tlab/qwen38-exl3-dflash2) | Alternative weights and speculative draft paths | Separate engine adapter, do not mix quantization and scheduler A/B |
| [Club-3090](https://github.com/noonghunna/club-3090) / [llama.cpp](https://github.com/ggml-org/llama.cpp) / [SGLang](https://github.com/sgl-project/sglang) | Reproducible recipes, GGUF reference, radix prefix cache, memory policies | Independent baselines, not dependency imports |
| [KVarN](https://github.com/huawei-csl/KVarN), [Quasar](https://github.com/signalnine/q27), [LittleBit](https://github.com/SamsungLabs/LittleBit) | Compressed cache, fused low-bit kernels, radical weight compression | Preserve correctness and licence; LittleBit is not deployment-ready proof |

## P1: session-aware harness/server collaboration

[Session-aware inference with NVIDIA Dynamo](https://pytorch.org/blog/session-aware-agentic-inference-with-nvidia-dynamo/) (2026-10-08), [Vesta](https://arxiv.org/abs/2610.14686) (Oct 10), [Routing and Cache Retention](https://arxiv.org/abs/2611.34584) (Nov 25), [Continuum](https://arxiv.org/abs/2511.02230), [RR-Evict](https://arxiv.org/abs/2609.32278), and [CacheScout](https://arxiv.org/abs/2608.14624) motivate managing a session, not just individual requests. Distributed routing is not useful on one card, but inter-turn gaps are.

Potential server/harness contract: stable opaque session ID; parent session/fork lineage; expected tool delay class (short, long, unknown); explicit session end; priority/deadline; measured cache-hit tokens; trace of prompt prefix changes. Treat hints as advisory and untrusted. Do not infer identity or cache hits from string similarity. Reuse only exact token/image/template/model prefix. Preserve auth/cache isolation and avoid content logging. The gateway now implements optional pseudonymous session affinity with bounded lookahead and starvation protection, but not measured cache affinity or engine retention. See [gateway guide](ampereforge-gateway.md).

Cache-retention experiment: repeat two 175k-capable agent sessions with 1s/10s/60s tool gaps and short interfering requests. Compare cache hit tokens, eviction/recompute, return TTFT, total job time and starvation. Establish an LRU/control baseline before proposing TTL or retention based on expected saved prefill cost divided by bytes and residence time. If supported by engine, test RAM tier; measure PCIe copies, RSS, host swap and exact recurrent-state recovery. A cache admission hint is not a reservation. Never re-use another session's private cache without explicit isolation policy.

## P2: frontier papers

- [KVSeal](https://arxiv.org/abs/2611.40469), Nov 30: lossless compressed cache with reported 1.3x resident compression, up to 1.19x end-to-end decode; lossless relative to represented cache, not recovery of prior quantization. Investigate kernel layout, compare on sm86 hybrid attention.
- [Glimpse](https://arxiv.org/abs/2611.39994), Nov 29: bandwidth-efficient speculative verification using draft attention. Edge focus; determine whether exact verification/quality gates apply to our DFlash2 path.
- [ASPIRE](https://arxiv.org/abs/2609.17943), Sep 16: async batched self-speculation and per-request draft lengths. Our one-sequence case needs evidence; current huge+prefix dynamic K remains incompatible.
- [SPIN](https://arxiv.org/abs/2604.26837), Apr 29: hierarchical memory with sparse attention. Study host/VRAM working set design only after measuring dense cache bandwidth and sparse quality.
- [KV-cache survey](https://arxiv.org/abs/2607.08057), Jul 9: use as index of compression, scheduling, transfer and retention techniques.

## P0 acceptance before optimizations

Run the 175k multimodal tool ladder on the physical single GPU; collect actual prefill, decode, queue, cache and VRAM evidence. Then isolate existing FP16 dequant, UVA and prefill flags. No new paper-based kernel should land in the default path without measured correctness, performance and memory tests. Gateway and UI are optional and cannot eliminate all OOM causes. Further experiments: bounded queue + real disconnects, prefix mutation, session retention/affinity, measured memory-fitting with separate CUDA scratch reserve, fairness/aging, then alternate kernels and weight formats.
