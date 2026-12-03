import unittest

import httpx
from gateway.server import create_app


class SessionUsageTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_gateway_usage_and_error(self):
        mode = {"error": False}
        async def handler(req):
            if req.url.path == "/health":
                return httpx.Response(200)
            body = (b'data: {"error":{"message":"private"}}\n\n' if mode["error"] else
                    b'data: {"usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":80}}}\n\n')
            return httpx.Response(200, headers={"content-type":"text/event-stream"},
                                  content=body+b"data: [DONE]\n\n")
        app = create_app("http://127.0.0.1:18020", "client", "engine",
                         transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://test",
                                         headers={"Authorization":"Bearer client",
                                                  "X-Ampere-Session":"private-session"}) as client:
                body = {"messages":[{"role":"user","content":"private fixture"}], "stream":True}
                response = await client.post("/v1/chat/completions", json=body)
                self.assertIn("[DONE]", response.text)
                mode["error"] = True
                await client.post("/v1/chat/completions", json=body)
                ledger = await client.get("/admin/sessions")
                self.assertNotIn("private-session", ledger.text)
                row = ledger.json()["sessions"][0]
                self.assertEqual(row["completed"], 1)
                self.assertEqual(row["requests"], 2)
                self.assertEqual(row["cached_tokens"], 80)
                self.assertEqual(row["cache_hit_fraction"], .8)
                board = (await client.get("/admin/queue")).json()
                self.assertEqual(board["jobs"][0]["state"], "failed")
                self.assertNotIn("private fixture", str(board))


if __name__ == "__main__":
    unittest.main()
