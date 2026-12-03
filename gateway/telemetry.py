"""Host-side physical GPU telemetry; deliberately separate from logical KV occupancy."""
import asyncio
import csv
import math
import time

FIELDS = ("index", "uuid", "name", "memory.total", "memory.used", "memory.free",
          "utilization.gpu", "temperature.gpu", "power.draw")


def parse_gpu_csv(text):
    rows = []
    for row in csv.reader(text.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != len(FIELDS):
            raise ValueError("unexpected nvidia-smi column count")
        index, uuid, name, *raw = (field.strip() for field in row)
        def number(value):
            try:
                result = float(value)
                return result if math.isfinite(result) and result >= 0 else None
            except ValueError:
                return None
        total, used, free, utilization, temp, power = map(number, raw)
        if not uuid or not name or not index.isdecimal():
            raise ValueError("invalid GPU identity")
        rows.append({"index": int(index), "uuid": uuid, "name": name,
                     "total_mib": total, "used_mib": used, "free_mib": free,
                     "utilization_pct": utilization, "temperature_c": temp, "power_w": power})
    if not rows:
        raise ValueError("no devices")
    return rows


class GpuSampler:
    """Rate-limited, single-flight samples. A failed sample never substitutes zero."""
    def __init__(self, ttl=2.0):
        self.ttl = ttl
        self.lock = asyncio.Lock()
        self.updated = None
        self.value = None

    async def sample(self):
        async with self.lock:
            now = time.monotonic()
            if self.updated is None or now - self.updated >= self.ttl:
                self.value = await self._read()
                self.updated = time.monotonic()
            return {**self.value, "age_s": round(time.monotonic() - self.updated, 3)}

    async def _read(self):
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            stdout, _ = await asyncio.wait_for(process.communicate(), 2)
            if process.returncode:
                return {"available": False, "reason": "nvidia-smi failed", "gpus": []}
            return {"available": True, "gpus": parse_gpu_csv(stdout.decode("utf-8"))}
        except FileNotFoundError:
            return {"available": False, "reason": "nvidia-smi not found", "gpus": []}
        except (OSError, ValueError, TimeoutError):
            return {"available": False, "reason": "GPU sample unavailable", "gpus": []}
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
