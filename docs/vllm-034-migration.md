# vLLM 0.34 migration audit

Target: vLLM 0.34.0, single RTX 3090 sm86, current Qwen3.8-27B quantized model, 196608 context with vision/tools. Current pin remains 0.33.0. [Release notes](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) identify new post-warmup cache sizing, MRV2-only runtime, ReplaySSM, cache-aware admission and separate prefill/decode graph capture. None is automatically equivalent to HyperQwen's patches.

The [machine-readable inventory](vllm-034-patch-audit.json) contains all 65 ordered base patches and 4 KVarN patches, their upstream manifest references, initial review lanes and unverified status. It is a review queue, not proof of portability. Other source overlays/plugins (FA2, pthfa, LSA, KVarN files) and the model preparation path still require ABI, build and functional review.

## First local check

Fetch or clone the official vLLM source into a separate directory, ensure the v0.34.0 tag exists, then run from AmpereForge root:

```bash
bash scripts/check-vllm-migration.sh /path/to/vllm v0.34.0
```

The check creates a disposable detached worktree, invokes the existing exact-context ordered patch helper, and deletes the temporary checkout. It stops on the first failure. An isolated patch failure is not proof of native replacement. After the first conflict, compare the affected source, locate the native change, record evidence, then re-export a patch against the new pin. Do not bypass correctness patches or apply with fuzz. Keep 0.33 as a reproducible control. Do not install v0.34 into the active environment.

## Acceptance sequence

1. Reconcile all patch and plugin interfaces, especially MRV1 removal, KVarN recycled-page correctness, GDN/MTP/DFlash state, authentication, and vision CPU offload.
2. Build in a dedicated environment with CUDA/driver/PyTorch compatibility verified; run upstream patch integrity and CPU tests.
3. Run cold/warm boot on one 3090 and compare fixed versus extensible cache separately. Verify actual max model length, cache geometry, allocator peaks and compile cache.
4. Run vision, tools, structured outputs, streaming usage, cancellation, short and deep residue tests. Require 175k real input within 196608.
5. Compare end-to-end sessions, long-context decode, prefill and cache-hit time. Only enable new cache-aware admission or ReplaySSM after correctness gates pass. Keep session-aware gateway FIFO as baseline to distinguish engine ordering from gateway ordering.
6. Only then change the default pin or recommend a new profile.

No migration check or GPU build has run in this environment. No patch was removed or declared redundant.
