import unittest

import httpx
from gateway.server import Board, create_app


class AffinityTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_board_affinity_and_fairness(self):
        board = Board(5, policy="affinity", window=3, max_overtakes=1, max_wait=60)
        a, b, a2, a3 = [board.reserve(s) for s in ("a", "b", "a", "a")]
        for job in (a, b, a2, a3):
            board.enqueue(job)
        board.finish(a, "completed", 200)
        self.assertEqual(board.active, a2.id)
        self.assertEqual(b.overtakes, 1)
        board.finish(a2, "completed", 200)
        self.assertEqual(board.active, b.id)
        board.finish(b, "completed", 200)
        board.finish(a3, "completed", 200)
        self.assertEqual(board.affinity_dispatches, 1)
        self.assertFalse(board.live)

    async def test_optional_session_limit(self):
        board = Board(4, session_limit=1)
        a = board.reserve("a")
        self.assertIsNone(board.reserve("a"))
        self.assertIsNotNone(board.reserve("b"))
        board.finish(a, "cancelled")
        self.assertIsNotNone(board.reserve("a"))


class PreflightTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.token_ids = [1] * 100
        self.metrics = "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n"
        self.renderer_status = 200

        async def handler(request):
            self.calls.append(request.url.path)
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/metrics":
                return httpx.Response(200, text=self.metrics)
            if request.url.path.endswith("/render"):
                return httpx.Response(self.renderer_status, json={"token_ids": self.token_ids})
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

        self.app = create_app("http://127.0.0.1:18020", "client", "engine",
                              preflight=True, max_context=128, lookahead=8,
                              idle_timeout=0.6, transport=httpx.MockTransport(handler))
        self.life = self.app.router.lifespan_context(self.app)
        await self.life.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                       base_url="http://test",
                                       headers={"Authorization": "Bearer client"})

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.life.__aexit__(None, None, None)

    async def submit(self, output=None):
        data = {"messages": [{"role": "user", "content": "private text"}]}
        if output is not None:
            data["max_tokens"] = output
        return await self.client.post("/v1/chat/completions", json=data)

    async def test_rendered_budget_success(self):
        response = await self.submit(20)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.calls, ["/health", "/metrics", "/metrics",
                         "/v1/chat/completions/render", "/v1/chat/completions"])
        job = (await self.client.get("/admin/queue")).json()["jobs"][0]
        self.assertEqual(job["prompt_tokens"], 100)
        self.assertEqual(job["output_tokens"], 20)

    async def test_oversized_context_never_dispatched(self):
        self.assertEqual((await self.submit(21)).status_code, 400)
        self.assertNotIn("/v1/chat/completions", self.calls)
        self.assertFalse(self.app.state.board.live)

    async def test_missing_output_cap_rejected(self):
        self.assertEqual((await self.submit()).status_code, 400)
        self.assertFalse(self.calls)

    async def test_missing_idle_metrics_fail_closed(self):
        self.metrics = "vllm:num_requests_running 0"
        self.assertEqual((await self.submit(20)).status_code, 503)
        self.assertNotIn("/v1/chat/completions/render", self.calls)
        self.assertFalse(self.app.state.board.live)

    async def test_unavailable_renderer_fail_closed(self):
        self.renderer_status = 404
        self.assertEqual((await self.submit(20)).status_code, 503)
        self.assertNotIn("/v1/chat/completions", self.calls)
        self.assertFalse(self.app.state.board.live)


if __name__ == "__main__":
    unittest.main()
