#!/usr/bin/env python3
"""Unified single-3090 acceptance runner; uses an already-started dedicated backend.

No engine startup, restart, cache clearing, GPU configuration or automatic tuning.
Results are local, synthetic tests only. A passing smoke is NOT a 175k pass.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit
import urllib.request

import harness
from gpu_calibration import Recorder, gpu_sample

ROOT = Path(__file__).resolve().parents[1]
GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting",
          "vllm:kv_cache_usage_perc", "vllm:num_preemptions_total")


def local_endpoint(url):
    p = urlsplit(url)
    return (p.scheme == "http" and p.hostname in ("127.0.0.1", "::1")
            and not p.username and not p.password and not p.query and not p.fragment
            and p.path in ("", "/"))


def stages(out, full, queue):
    result = [
        ("vision", ["bench/vision_smoke.py"], 300),
        ("agent-smoke", ["bench/agent_context_ladder.py", "--tag", "smoke", "--depths", "1000",
                         "--repeat", "1", "--output", str(out / "agent-smoke.json")], 600),
    ]
    if full:
        result.extend([
            ("agent-long", ["bench/agent_context_ladder.py", "--tag", "full", "--depths",
                            "32000", "96000", "128000", "175000", "--repeat", "2",
                            "--output", str(out / "agent-long.json")], 21600),
            ("decode", ["bench/agent_decode_probe.py", "--tag", "full", "--depths",
                        "32000", "96000", "128000", "175000", "--repeat", "3",
                        "--output", str(out / "decode.json")], 21600),
            ("session-return", ["bench/session_reuse.py", "--tag", "direct", "--depth",
                                "175000", "--interference-depth", "32000", "--gap", "10",
                                "--output", str(out / "session.json")], 14400),
        ])
    if queue:
        for depth in (32000, 175000) if full else (1000,):
            result.append((f"queue-{depth}", ["bench/queue_pressure.py", "--depth", str(depth),
                           "--clients", "6", "--output", str(out / f"queue-{depth}.json")], 14400))
    return result


def snapshot():
    with urllib.request.urlopen(harness.request("/health"), timeout=5) as response:
        if response.status != 200:
            raise RuntimeError("backend unhealthy")
    values = harness.metrics(*GAUGES, timeout=5)
    if not all(name in values for name in GAUGES[:2]):
        raise RuntimeError("queue metrics unavailable")
    return values


def idle(values):
    return values.get(GAUGES[0]) == 0 and values.get(GAUGES[1]) == 0


def write_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--profile", required=True, help="Operator label; not a verified runtime digest")
    p.add_argument("--full", action="store_true", help="Run long-context workload; can take hours")
    p.add_argument("--queue", action="store_true", help="Saturate ONLY an isolated bounded-admission backend")
    p.add_argument("--isolated", action="store_true", help="Confirm no other clients or GPU workloads")
    a = p.parse_args()
    if not a.isolated:
        p.error("requires explicit --isolated on a dedicated test instance")
    if not local_endpoint(harness.base_url()):
        p.error("direct backend must be a numeric loopback HTTP origin")
    if os.getenv("AMPERE_TEST_API"):
        p.error("unset AMPERE_TEST_API; this suite targets the direct backend")
    identity = gpu_sample()
    before = snapshot()
    if not idle(before):
        p.error("backend must be idle")
    out = a.output_dir.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True, timeout=5).stdout.strip()
    report = {"schema": 1, "profile_label": a.profile, "checkout_revision": revision,
              "gpu": identity, "mode": "full" if a.full else "smoke",
              "queue_requested": a.queue, "status": "in_progress", "stages": []}
    report_file = out / "acceptance.json"
    write_report(report_file, report)
    recorder = Recorder(out / "gpu.jsonl")
    recorder.start()
    try:
        for name, command, timeout in stages(out, a.full, a.queue):
            recorder.mark(name)
            row = {"name": name, "status": "in_progress"}
            report["stages"].append(row)
            write_report(report_file, report)
            begin = time.monotonic()
            try:
                initial = snapshot()
                if not idle(initial):
                    raise RuntimeError("backend not idle")
                # Logs stay in the local private output directory; review before sharing.
                with (out / (name + ".log")).open("x") as log:
                    proc = subprocess.run([sys.executable, *command], cwd=ROOT,
                                          stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
                row["exit_code"] = proc.returncode
                final = snapshot()
                row["idle_after"] = idle(final)
                preempt = GAUGES[3]
                if preempt in initial and preempt in final:
                    row["preemption_delta"] = final[preempt] - initial[preempt]
                row["status"] = "passed" if (proc.returncode == 0 and row["idle_after"]
                                             and row.get("preemption_delta") == 0) else "failed"
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                row["status"] = "failed"
                row["error_type"] = type(exc).__name__
            row["elapsed_s"] = round(time.monotonic() - begin, 3)
            write_report(report_file, report)
            print(name, row["status"], flush=True)
            if row["status"] != "passed":
                report["status"] = "failed"
                break
        else:
            report["status"] = "passed"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    finally:
        report["telemetry"] = recorder.stop()
        phases = report["telemetry"]["phases"]
        if report["status"] == "passed" and (not report["telemetry"]["complete"]
                or any(row["name"] not in phases for row in report["stages"])):
            report["status"] = "inconclusive"
        write_report(report_file, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
