"""Read-only engine capability contract. Unknown is not unsupported."""
from dataclasses import dataclass, asdict

import httpx
from .policy import parse_metrics


@dataclass(frozen=True)
class Capability:
    engine: str
    healthy: bool
    model_listing: bool | None
    metrics: bool | None
    native_queue_metrics: bool | None
    renderer: bool | None = None
    cache_eviction_api: bool | None = None
    host_cache: bool | None = None
    vision: bool | None = None
    tools: bool | None = None

    def snapshot(self):
        return asdict(self)


async def discover(client):
    """Probe only bounded read-only endpoints, never generate or clear caches."""
    async def probe(path):
        try:
            async with client.stream("GET", path, timeout=3) as response:
                if response.status_code in (404, 405):
                    return False, None
                if response.status_code != 200:
                    return None, None
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=65536):
                    if len(body) + len(chunk) > 1024*1024:
                        return None, None
                    body.extend(chunk)
                return True, bytes(body)
        except httpx.HTTPError:
            return None, None

    health, _ = await probe("/health")
    models, _ = await probe("/v1/models")
    metrics, body = await probe("/metrics")
    native = None
    if metrics and body is not None:
        values = parse_metrics(body.decode("utf-8", errors="replace"))
        native = all(values[k] is not None for k in
                     ("vllm:num_requests_running", "vllm:num_requests_waiting"))
    return Capability("vllm-compatible" if native else "unknown", health is True,
                      models, metrics, native)
