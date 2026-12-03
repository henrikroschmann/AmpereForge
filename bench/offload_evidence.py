"""Conservative CPU-tier transfer evidence from comparable counter samples."""
import math


def capture(samples):
    """Select one counter family per direction, preserve label sets internally."""
    result = {"load": {}, "store": {}}
    for direction, flat, tag in (
        ("load", "vllm:kv_offload_load_bytes_total", '"CPU_to_GPU"'),
        ("store", "vllm:kv_offload_store_bytes_total", '"GPU_to_CPU"'),
    ):
        direct = {labels: value for name, labels, value in samples if name == flat}
        fallback = {labels: value for name, labels, value in samples
                    if name == "vllm:kv_offload_total_bytes_total" and tag in labels}
        values = direct or fallback
        if values and all(math.isfinite(v) and v >= 0 for v in values.values()):
            result[direction] = {"family": flat if direct else "vllm:kv_offload_total_bytes_total",
                                 "values": values}
    return result


def delta(before, after, direction):
    a, b = before.get(direction), after.get(direction)
    if not a or not b or a["family"] != b["family"]:
        return None
    if a["values"].keys() != b["values"].keys():
        return None
    differences = [b["values"][label] - value for label, value in a["values"].items()]
    if any(v < 0 for v in differences):
        return None
    return sum(differences)


def evidence(before, after):
    loaded, stored = delta(before, after, "load"), delta(before, after, "store")
    return {"cpu_to_gpu_bytes": loaded, "gpu_to_cpu_bytes": stored,
            "load_observed": loaded > 0 if loaded is not None else None,
            "exclusive_request_attribution": False}
