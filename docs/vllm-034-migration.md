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

## Target-source review (v0.34.0)

Inspected the actual target tag, not only release notes. The migration remains unbuilt; no patch is retired by this review.

| Source at v0.34.0 | Finding | Implication |
| --- | --- | --- |
| [scheduler configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py#L223-L243) | cache_aware_admission_window defaults to 0; prefix-cached requests within a bounded FCFS window can be admitted ahead of cold ones. Requires prefix caching and fcfs. Threshold defaults to 0.5 occupancy. | Prefer native exact cache-hit admission to guessing from session IDs, if validated. Start at window 0, compare 2 or 3 with identical traces. Native fairness differs from our gateway's age/overtake policy. |
| [GPU worker memory profile](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py#L673-L783) | Manual kv_cache_memory_bytes still bypasses ordinary profiling; non-pinned path has scoped allocator split limit and new model-runner configuration context. | Do not assume manual pinned pool benefits from automatic sizing. Rebase memory-profile-after-warmup and pinned-kv-empty-cache against actual semantics. |
| [GPU worker VMM/extend](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py#L978-L1025) | Native extensible cache checks VMM availability and can disable itself; final committed cache may trigger adaptive verification profiling again. | Check sm86 driver/VMM, KVarN allocation geometry, connector support and actual enabled state, rather than assuming boot means VMM was used. |
| [finalize_extensible_kv_cache](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_planning.py#L1864-L1915) | Final block count is constrained by post-warmup measurements. Automatic max_model_len is fitted again to usable pool when original_max_model_len == -1. | Explicit 196608 context remains our acceptance requirement; fail if auto-fit silently delivers less than the target. Adapt seat-budget diagnostics to final geometry. |
| [legacy gpu_model_runner.py](https://github.com/vllm-project/vllm/tree/v0.34.0/vllm/v1/worker) | The old path no longer resolves at this tag. | Audit affected patches for MRV1 removal; do not mechanically apply old hunks. |

### Scheduler authority experiment

The current gateway defaults to a single active request and native FCFS. In this configuration the native scheduler cannot reorder multiple waiting gateway jobs because they have not arrived at the engine. A future native-window experiment must allow a measured number of in-flight upstream requests (while preserving the engine's active seat limit and bounded queue). Do not turn on both reordering policies at once.

Run independent arms:
1. Current 0.33 native FCFS / gateway FIFO.
2. Current 0.33 gateway affinity with one active seat.
3. Migrated 0.34 native FCFS; gateway FIFO/passthrough admission with bounded in-flight depth.
4. Migrated 0.34 native cache-aware admission with the same in-flight depth; vary window only.

Arms 3 and 4 need a gateway concurrency change not implemented yet. First test directly against the isolated native engine. Compare actual cache hit tokens, queue wait, p95 completion latency, preemptions, fairness and retrieval quality; do not optimize aggregate throughput at the expense of 175k vision/tool correctness. Do not copy native logic into the gateway or enable it by default before migration validation.

### Memory and host-tier gates

Keep fixed-pool versus native extensible cache as separate experiments. Capture cold/warm startup and runtime with [GPU acceptance](ampereforge-gpu-acceptance.md). Use engine allocator-level reports for non-KV and group geometry. Compare native RAM offload with no-offload control, recording actual transfer counter evidence as described in [native cache hooks](ampereforge-cache-hooks.md). Native event observation is diagnostic only and must be disabled for headline throughput unless its overhead is explicitly measured.
