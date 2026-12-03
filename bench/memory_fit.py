"""Conservative, offline GPU memory fitting from measured calibration data.

All sizes are integer bytes. No CUDA allocations, guessed model geometry, or
automatic engine mutation. The result is a candidate for physical validation.
"""
import argparse
import json
from pathlib import Path


def integer(data, key, minimum=0):
    value = data.get(key)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def plan(data):
    if not isinstance(data, dict):
        raise ValueError("calibration must be an object")
    total = integer(data, "total_bytes", 1)
    external = integer(data, "external_peak_bytes")
    fixed = integer(data, "non_kv_peak_bytes", 1)
    reserve = integer(data, "safety_reserve_bytes", 1)
    group_bytes = integer(data, "logical_group_bytes", 1)
    group_tokens = integer(data, "logical_group_tokens", 1)
    max_context = integer(data, "max_context_tokens", 1)
    target_input = integer(data, "target_input_tokens", 1)
    output = integer(data, "output_tokens", 1)
    lookahead = integer(data, "lookahead_tokens")
    # Group cost MUST be calibrated for the entire hybrid cache layout, not
    # inferred from attention head count. Include recurrent and drafter state
    # in fixed or group cost, but never both.
    available = total - external - fixed - reserve
    groups = max(0, available // group_bytes)
    pool = groups * group_bytes
    context = min(max_context, groups * group_tokens)
    required = target_input + output + lookahead
    required_groups = (required + group_tokens - 1) // group_tokens
    required_pool = required_groups * group_bytes
    fit = available >= required_pool and required <= max_context
    return {
        "schema": 1, "kind": "offline-calibrated-candidate",
        "target_fits_estimate": fit, "available_pool_bytes": max(0, available),
        "candidate_pool_bytes": pool, "candidate_context_tokens": context,
        "required_total_tokens": required, "required_pool_bytes": required_pool,
        "remaining_input_tokens": max(0, context - output - lookahead),
        "unallocated_bytes": total - external - fixed - pool,
        "reason": "candidate requires GPU validation" if fit else
                  "insufficient calibrated memory or configured context limit",
        "apply_automatically": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = plan(json.loads(args.calibration.read_text()))
    body = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(body)
    else:
        print(body, end="")
    return 0 if result["target_fits_estimate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
