import asyncio
import unittest
import httpx
from gateway.server import Board, create_app


class BoardTest(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_cancel_and_capacity(self):
        board = Board(3, history=2)
        a, b, c = [board.reserve() for _ in range(3)]
        self.assertIsNone(board.reserve())
        for job in (a, b, c):
            board.enqueue(job)
        self.assertEqual(board.active, a.id)
        self.assertTrue(board.cancel(b.id))
        self.assertFalse(board.cancel(a.id))
        self.assertTrue(b.ready.is_set())
        self.assertIsNone(board.reserve())  # cancelled body still held by handler
        board.finish(b, 'cancelled', 409)
        board.finish(a, 'completed', 200)
        self.assertEqual(board.active, c.id)
        board.finish(c, 'completed', 200)
        self.assertEqual(len(board.history), 2)
        self.assertFalse(board.live)


class GatewayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        async def handler(req):
            self.calls.append(req)
            if req.url.path == '/health':
                return httpx.Response(200)
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=b'data: {"choices":[]}\n\ndata: [DONE]\n\n')
        self.app = create_app('http://127.0.0.1:18020', 'client', 'engine', max_body=512,
                              transport=httpx.MockTransport(handler))
        self.life = self.app.router.lifespan_context(self.app)
        await self.life.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://test')
        self.headers = {'Authorization': 'Bearer client'}

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.life.__aexit__(None, None, None)

    async def test_auth_body_and_media_limits(self):
        self.assertEqual((await self.client.get('/admin/queue')).status_code, 401)
        self.assertEqual((await self.client.post('/v1/chat/completions', headers=self.headers, content=b'x'*513)).status_code, 413)
        body = {'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':'https://example.com/image.png'}}]}]}
        self.assertEqual((await self.client.post('/v1/chat/completions', headers=self.headers, json=body)).status_code, 400)
        self.assertFalse(self.calls)
        self.assertFalse(self.app.state.board.live)

    async def test_stream_and_redacted_board(self):
        body = {'messages':[{'role':'user','content':'private fixture'}], 'stream':True}
        r = await self.client.post('/v1/chat/completions', headers=self.headers, json=body)
        self.assertEqual(r.status_code, 200)
        self.assertIn('[DONE]', r.text)
        self.assertEqual(self.calls[-1].headers['Authorization'], 'Bearer engine')
        self.assertIn('private fixture', self.calls[-1].content.decode())
        board = await self.client.get('/admin/queue', headers=self.headers)
        self.assertNotIn('private fixture', board.text)
        self.assertEqual(board.json()['jobs'][0]['state'], 'completed')
        self.assertIsNone(board.json()['active'])

    async def test_full_queue_returns_503(self):
        for _ in range(4):
            self.app.state.board.reserve()
        r = await self.client.post('/v1/chat/completions', headers=self.headers, json={'messages':[]})
        self.assertEqual(r.status_code, 503)
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
