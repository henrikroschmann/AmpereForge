# Single-card inference research (2026-12-03)

Scope: Qwen3.8-27B, RTX 3090 sm86, >=175k actual input, 196608 total context, vision, streaming and tool calling. All external figures are reported, not reproduced. Compare at the same model/checkpoint where possible; otherwise label quantization and quality differences. Record GPU power, clocks, actual input/output, thinking/sampling, cache format, cache hit, commit, concurrency and cold vs warm. Do not rank using incompatible workloads.

## Sources and transferable ideas

| Project | Evidence / technique | Experiment |
| --- | --- | --- |
| [HyperQwen long context](https://github.com/syv-ai/HyperQwen/blob/main/docs/long-context.md) | KVarN k4v2 245760 DFlash2 limit; MTP at 112648 tokens 68.1 t/s FP8 vs 32 KVarN on QA/summary; needle at 240k in batch | Compare MTP huge, DFlash2 huge, and no-spec huge; profile verify attention and quantized cache reads |
| [tqLLM](https://tqllm.com/performance) / [source](https://github.com/turbo-tan/tqllm) | TQ3_4S-v2/T4KV + DFlash2, greedy code, 194429 actual tokens at 144.4 t/s, 256k ~107 t/s; QSA sparse attention is a separate model/indexer | Investigate block layout, fused dequant/attention and chain verification; evaluate as external baseline, not a drop-in patch |
| [OpenJet](https://www.openjet.dev/benchmarks) / [megakernel](https://github.com/L-Forster/open-jet/tree/master/megakernel) | Q4_K_M same-checkpoint comparison: 121.2 t/s short reasoning, 96 at 98k, Q8 cache; mixed 5-bit KV preset with recent window offers ~234k capacity | Investigate mixed precision/recent-window protection and GPU-side verification; test actual 175k and vision separately |
| [NInfer](https://github.com/Don-Chad/ninfer-3090/blob/master/docs/performance.md) / [profiles](https://github.com/Don-Chad/ninfer-3090/blob/master/docs/maintainer/launcher-profiles.md) | ReplaySSM, rk8v4 cache, MTP/DFlash2, n-gram copy, tuned 262k profile | Study recurrent rollback/replay cost and layout, compare external server and quality |
| [QEngine](https://github.com/bpx03/QEngine) | CUDA INT4, fused paths, quality checks with BF16 logprob/KL; headline November results are 3x3090 | Reproduce on one GPU if supported, use KL/top-1 at deep positions as quality methodology |
| [Club-3090](https://github.com/noonghunna/club-3090/blob/master/docs/SINGLE_CARD.md) / [engines](https://github.com/noonghunna/club-3090/blob/master/docs/INFERENCE_ENGINES.md) | vLLM/SGLang/llama.cpp and specialized engine recipes, context ladders, sustained agent regressions | Adopt repeatable long-session and regression methodology; don't infer 1-GPU results from TP2 |
| [ExLlamaV3 DFlash2 experiment](https://github.com/r0b0tlab/qwen38-exl3-dflash2) / [EXL3 vision plugin model](https://huggingface.co/JRamirez-UAB/Qwen3.8-27B-pi-EXL3-3.85bpw-24GB) | Reported EXL3 4bpw + draft at 262k and separate vLLM EXL3 vision integration | Evaluate a different weight format only after model quality and multimodal API checks; upstream HyperQwen #103 is related but not the same checkpoint |
| [KVarN](https://github.com/huawei-csl/KVarN) | Hadamard/variance normalization, quantization-aware cache layout independent of weights | Compare current port with original implementation; measure kernel bandwidth and error at depth |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | Existing GGUF control, cache quantization, MTP and broad tooling | Retain baseline; compare on real tasks and identical API tests where supported |

Other research lanes: SGLang radix/prefix caching and HiCache; vLLM native offload, int4 per-token-head, TurboQuant; sparse attention (HyperQwen already has LSA for MTP long mode); Prism ternary/Bonsai and LittleBit as distinct model-quality experiments, not interchangeable with W4A16. Verify project and model licenses before copying code or redistributing weights; no third-party code imported in this change.

## Prioritized experiments

P0: validate actual 175k combined image + tool-call + follow-up and measure cold vs cached latency. Use upstream tests plus the new agent ladder. Compare identical fixtures and repeat with different images. Record actual context, finish reason, API usage, errors, GPU and host memory, cache counters, speculation and preemption. Run with only target GPU visible.

P1: existing launcher options, one change at a time:
- Keep baseline profile. Compare text-only vs vision offloaded, DFlash2 vs MTP vs no speculation, cache on/off. Do not assume a 240k configured limit is a measured 240k request. MTP huge defaults to PIECEWISE for correctness; never override to FULL.
- Test EMBED_UVA=1 separately: upstream documents ~1.25 GiB device savings, ~2.1 GiB host RAM. DFlash2 huge pins KV_MEM=5261334938; savings do not automatically expand that pool. First measure peak VRAM and speed at unchanged pool; only then test larger pinned pool with explicit headroom and rollback.
- Test KVARN_FP16_DEQUANT=1 separately where supported; compare kernel time, long-position quality and residue checks before changing defaults.
- Compare MTP long PTH_FA and LSA only within supported profiles (150k control, not a 175k pass; automatic PTH_FA path excludes VISION=1). Never force unsupported combinations. DYNAMIC_K with huge and prefix caching is explicitly refused.
- CPU KV offload can improve residency but introduces PCIe traffic and hybrid state replay boundaries; evaluate only after single-stream baseline.
P2: profile with Nsight Systems/Compute on target machine. Attribute time to GDN recurrent updates/rollback, weight GEMMs, cache dequant/attention, launches, prefill, scheduler and PCIe. Explore fused low-bit cache reads or mixed precision only if that component dominates. Require deep logprob comparisons, multimodal/task accuracy and cache reuse correctness.
P3: consider EXL3 / alternate quantized model weights or specialized engines as separate backends, preserving vLLM compatibility. Don't transplant kernels without geometry, ABI, licensing and regression review.

## Measurement contract

A candidate may be faster but is rejected if it fails combined 175k vision/tools, returns truncated output, silently corrupts content, or needs an unsupported launch option. A pass at 175k input leaves output budget inside 196608 total. Compare end-to-end task time, cold/cached TTFT, decode and actual GPU memory. Report failure/unsupported rather than hiding cases. No kernel changes or GPU speedup claims yet.
