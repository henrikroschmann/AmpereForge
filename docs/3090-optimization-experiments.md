# Controlled single-3090 optimization experiments

All profiles are opt-in; no change to default launchers or model weights. All hold the configured maximum length, request seats, vision and KV pool fixed.

| Arm | File | Changed variable | Hypothesis |
| --- | --- | --- | --- |
| A | 3090-agent-vision-control.env.example | none | Control at 196608 |
| B | 3090-agent-vision-fp16.env.example | KVARN_FP16_DEQUANT=1 | Lower register use and less spilling in fused decode/verify |
| C | 3090-agent-vision-uva.env.example | EMBED_UVA=1 | More free device memory at a possible PCIe cost |

Source: [KVarN tuning](../kvarn/README.md), [single-user launcher](../single-user/start_qwen.sh), [upstream #240](https://github.com/syv-ai/HyperQwen/pull/240), [upstream #281](https://github.com/syv-ai/HyperQwen/issues/281).

## Reproduce

Use a dedicated checkout and model/cache storage. Stop existing model serving on the intended GPU. The default upstream compose pulls an upstream image, not a local fork build. For an exact baseline, use an immutable upstream image corresponding to the baseline if available, or build locally from the pinned checkout (`docker compose build`). Record the image ID and code SHA; do not infer server revision from the client checkout.

On a mixed GPU machine, inspect `nvidia-smi -L` and append `GPU_COUNT=all` and `CUDA_VISIBLE_DEVICES=GPU-...` with the actual RTX 3090 UUID to the dedicated .env, before starting. Check the container/engine sees the correct card, including launcher-specific device detection. Do not mix a running 4060 Ti workload into system power/VRAM measurements. Do not commit .env or publish model requests.

For each arm in a separate server session, preserving the same power limit, model revision, flags and seed:

1. Back up any existing .env; copy the selected example into .env. Set a local API key using make keygen. Preserve the same GPU selection across arms.
2. Start the server, wait for health, run make doctor. Record actual max_model_len and KV pool. Warm all relevant paths (FP16 dequant has a distinct compile key); do not count cold compilation as inference. Report failed boots explicitly.
3. Run the synthetic long-context vision/tool ladder using the same seeds. Run the text-only control separately if desired. 
4. Run the decode probe at 32k/96k/128k/175k with the same seeds and output budget. Repeat at least three times; alternate arms when practical. Record per-run data; report medians and ranges rather than selecting the best result.
5. Run upstream vision, API and prefix residue checks. Do not enable the experimental shared-dequant verify kernel: upstream documents corrupt proposals. Never override MTP huge's PIECEWISE safety behavior.

Example from the repo root, after configuring the chosen arm and starting the service:

```sh
python3 bench/agent_context_ladder.py --tag B --depths 32000 96000 128000 175000 --repeat 2 --output /tmp/hq-B-agent.json
python3 bench/agent_decode_probe.py --tag B --depths 32000 96000 128000 175000 --repeat 3 --output /tmp/hq-B-decode.json
```

Record GPU memory/power/clocks/temp and utilization separately, for example:
```sh
nvidia-smi --id=GPU-REPLACE --query-gpu=timestamp,uuid,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem,temperature.gpu --format=csv -lms 200 > /tmp/hq-B-gpu.csv
```
Stop the sampler after the run. Capture server logs, host memory, GPU driver, image digest, GPU power cap, PCIe width/link speed and the actual active profile (redact keys).

## Acceptance and future work

Keep A unless B or C wins on the actual 175k workload without correctness regressions or unstable memory. Profile B is a plausible performance win; profile C primarily targets headroom. It cannot be credited with more context until an explicit larger KV_MEM is tested, because the DFlash2 huge pool is pinned. Do not combine B and C until each is evaluated independently. Only then try a measured pool expansion in small increments with reserve for graph capture, vision and transient tensors. Do not assume the documented +1.25 GiB device savings from MTP long apply unchanged to DFlash2 huge.

Additional leads: [llamAmpere](https://github.com/JakeATX/llamAmpere) adapts D-LSA with block selection and host offload; [Quasar q27](https://github.com/signalnine/q27) uses fused low-bit GEMV and cache variants; [HyperQwen LSA](../lsa/README.md) already implements an experimental dense-to-sparse route for MTP long. Evaluate sparse attention quality at deep positions and vision compatibility before porting it to huge mode. None of these candidates has been validated on this fork's combined target workload.
