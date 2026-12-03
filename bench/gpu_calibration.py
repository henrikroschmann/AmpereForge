#!/usr/bin/env python3
"""Sample a single RTX 3090 and host memory; never change GPU allocations.

Standalone observation can span an operator-controlled boot or warmup.
The acceptance runner also uses this sampler during individual test phases.
Sampled peaks are lower bounds, not allocator-level maxima.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

FIELDS = ("uuid", "name", "memory.total", "memory.used", "memory.free",
          "utilization.gpu", "power.draw", "temperature.gpu")


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n >= 0 else None
    except ValueError:
        return None


def parse_sample(text):
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != len(FIELDS):
        raise ValueError("expected exactly one physical GPU")
    uuid, name, *values = (field.strip() for field in rows[0])
    if not uuid or "RTX 3090" not in name or "3090 Ti" in name:
        raise ValueError("expected RTX 3090, not another GPU")
    total, used, free, util, power, temp = map(number, values)
    if total is None or total < 23000 or total > 25000 or used is None or free is None:
        raise ValueError("missing or unexpected 24 GiB GPU memory")
    if used > total or free > total:
        raise ValueError("invalid GPU memory sample")
    return dict(uuid=uuid, name=name, total_mib=total, used_mib=used,
                free_mib=free, utilization_pct=util, power_w=power, temperature_c=temp)


def gpu_sample():
    proc = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                           "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, timeout=5, check=True)
    return parse_sample(proc.stdout)


def host_sample():
    wanted = {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in wanted:
                fields = value.split()
                if len(fields) == 2 and fields[1] == "kB":
                    values[key] = int(fields[0]) * 1024
    except (OSError, ValueError):
        values = {}
    try:
        shm = os.statvfs("/dev/shm")
        available = shm.f_bavail * shm.f_frsize
    except OSError:
        available = None
    return {"host_memory_bytes": values, "host_shm_available_bytes": available}


def summarize(rows, failures):
    by_phase = {}
    for row in rows:
        phase = row["phase"]
        gpu = row["gpu"]
        item = by_phase.setdefault(phase, {"samples": 0, "sampled_peak_gpu_used_mib": 0,
                                          "sampled_min_gpu_free_mib": gpu["free_mib"],
                                          "sampled_min_host_available_bytes": None})
        item["samples"] += 1
        item["sampled_peak_gpu_used_mib"] = max(item["sampled_peak_gpu_used_mib"], gpu["used_mib"])
        item["sampled_min_gpu_free_mib"] = min(item["sampled_min_gpu_free_mib"], gpu["free_mib"])
        available = row["host_memory_bytes"].get("MemAvailable")
        if available is not None:
            current = item["sampled_min_host_available_bytes"]
            item["sampled_min_host_available_bytes"] = available if current is None else min(current, available)
    return {"kind": "sampled-total-memory-not-allocator-calibration",
            "samples": len(rows), "sampling_failures": failures, "phases": by_phase,
            "complete": bool(rows) and not failures,
            "automatic_pool_recommendation": False}


class Recorder:
    """One sampler thread, bounded by the enclosing test duration; stream rows to disk."""
    def __init__(self, path, *, interval=0.5, sampler=gpu_sample):
        if not math.isfinite(interval) or interval < 0.2:
            raise ValueError("sample interval must be >= 0.2 seconds")
        self.path, self.interval, self.sampler = Path(path), interval, sampler
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.phase = "idle"
        self.failures = 0
        self.summary_rows = {}
        self.start_time = time.monotonic()
        self.identity = None
        self.thread = None

    def mark(self, phase):
        with self.lock:
            self.phase = phase

    def start(self):
        if self.thread is not None:
            raise RuntimeError("recorder already started")
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            with self.path.open("x", encoding="utf-8") as out:
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    with self.lock:
                        phase = self.phase
                    try:
                        gpu = self.sampler()
                        identity = (gpu["uuid"], gpu["total_mib"])
                        if self.identity is None:
                            self.identity = identity
                        if identity != self.identity:
                            raise ValueError("GPU identity changed during capture")
                        row = {"elapsed_s": round(time.monotonic() - self.start_time, 4),
                               "phase": phase, "gpu": gpu, **host_sample()}
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        # Keep only phase aggregates, not an unbounded in-memory trace.
                        item = self.summary_rows.setdefault(phase, {
                            "samples": 0, "sampled_peak_gpu_used_mib": 0,
                            "sampled_min_gpu_free_mib": gpu["free_mib"],
                            "sampled_min_host_available_bytes": None})
                        item["samples"] += 1
                        item["sampled_peak_gpu_used_mib"] = max(item["sampled_peak_gpu_used_mib"], gpu["used_mib"])
                        item["sampled_min_gpu_free_mib"] = min(item["sampled_min_gpu_free_mib"], gpu["free_mib"])
                        available = row["host_memory_bytes"].get("MemAvailable")
                        if available is not None:
                            old = item["sampled_min_host_available_bytes"]
                            item["sampled_min_host_available_bytes"] = available if old is None else min(old, available)
                    except (OSError, ValueError, subprocess.SubprocessError):
                        self.failures += 1
                    self.stop_event.wait(max(0, self.interval - (time.monotonic() - started)))
        except OSError:
            self.failures += 1

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        samples = sum(row["samples"] for row in self.summary_rows.values())
        return {"kind": "sampled-total-memory-not-allocator-calibration",
                "samples": samples, "sampling_failures": self.failures,
                "phases": self.summary_rows, "complete": bool(samples) and not self.failures,
                "gpu_identity": self.identity, "automatic_pool_recommendation": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("cold-boot", "warm-boot", "idle", "workload"), required=True)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= 86400:
        parser.error("seconds must be between 1 and 86400")
    gpu_sample()
    args.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
    recorder = Recorder(args.output_dir / "gpu.jsonl", interval=args.interval)
    recorder.mark(args.phase)
    recorder.start()
    try:
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        report = recorder.stop()
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
