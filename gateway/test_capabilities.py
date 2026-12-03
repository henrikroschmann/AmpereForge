import unittest
import httpx
from gateway.capabilities import discover


class CapabilityTest(unittest.IsolatedAsyncioTestCase):
    async def test_native_metrics_not_inferred_features(self):
        async def handler(req):
            if req.url.path == "/metrics":
                return httpx.Response(200, text="vllm:num_requests_running 0\nvllm:num_requests_waiting 0")
            return httpx.Response(200)
        async with httpx.AsyncClient(base_url="http://127.0.0.1",
                                     transport=httpx.MockTransport(handler)) as client:
            result = await discover(client)
        self.assertTrue(result.healthy)
        self.assertTrue(result.native_queue_metrics)
        self.assertIsNone(result.vision)
        self.assertIsNone(result.cache_eviction_api)

    async def test_missing_and_failed_endpoints(self):
        async def handler(req):
            return httpx.Response(404 if req.url.path == "/metrics" else 503)
        async with httpx.AsyncClient(base_url="http://127.0.0.1",
                                     transport=httpx.MockTransport(handler)) as client:
            result = await discover(client)
        self.assertFalse(result.healthy)
        self.assertFalse(result.metrics)
        self.assertIsNone(result.native_queue_metrics)
        self.assertIsNone(result.model_listing)


if __name__ == "__main__":
    unittest.main()
