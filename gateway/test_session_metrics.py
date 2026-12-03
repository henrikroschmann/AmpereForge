import json
import unittest
from gateway.session_metrics import ResponseObserver, SessionLedger, Usage, usage_of


def frame(prompt, completion, cached):
    return {"usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


class ObserverTest(unittest.TestCase):
    def test_fragmented_stream_latest_usage_and_done(self):
        observer = ResponseObserver(True)
        data = (b": keep-alive\r\n\r\n" + b"data: " + json.dumps(frame(100, 1, 80)).encode()
                + b"\n\ndata: " + json.dumps(frame(100, 9, 80)).encode() + b"\r\n\r\ndata: [DONE]\n\n")
        for byte in data:
            observer.feed(bytes([byte]))
        self.assertEqual(observer.finish(), Usage(100, 9, 80))
        self.assertTrue(observer.done)
        self.assertFalse(observer.error)

    def test_error_even_with_done(self):
        observer = ResponseObserver(True)
        observer.feed(b'data: {"error":{"message":"private"}}\n\ndata: [DONE]\n\n')
        self.assertTrue(observer.done)
        self.assertTrue(observer.error)
        self.assertIsNone(observer.finish())

    def test_bounded_and_unknown(self):
        observer = ResponseObserver(True, limit=32)
        observer.feed(b"data: " + b"x"*1000 + b"\n\ndata: [DONE]\n\n")
        self.assertTrue(observer.done)
        self.assertTrue(observer.incomplete)
        self.assertLessEqual(len(observer.buffer), 32)
        self.assertIsNone(observer.finish())
        self.assertEqual(usage_of(frame(10, 5, 11)), Usage(10, 5, None))
        self.assertEqual(usage_of(frame(True, 5, 0)), Usage(None, 5, None))

    def test_nonstream(self):
        observer = ResponseObserver(False)
        observer.feed(json.dumps(frame(200, 15, 0)).encode())
        self.assertEqual(observer.finish(), Usage(200, 15, 0))
        small = ResponseObserver(False, limit=10)
        small.feed(b"x"*100)
        self.assertTrue(small.incomplete)
        self.assertIsNone(small.finish())


class LedgerTest(unittest.TestCase):
    def test_reports_only_known_cache(self):
        ledger = SessionLedger(clock=lambda: 10)
        ledger.record("a", Usage(100, 5, 80), True)
        ledger.record("a", Usage(200, 6, None), True)
        ledger.record("a", Usage(100, 9, 100), False)
        row = ledger.snapshot()["sessions"][0]
        self.assertEqual(row["requests"], 3)
        self.assertEqual(row["completed"], 2)
        self.assertEqual(row["prompt_tokens"], 300)
        self.assertEqual(row["cache_reports"], 1)
        self.assertEqual(row["cache_hit_fraction"], .8)
        self.assertIsNone(row["last_cached_tokens"])

    def test_metadata_lru(self):
        ledger = SessionLedger(2)
        for session in ("a", "b", "a", "c", ""):
            ledger.record(session, None, True)
        self.assertEqual([r["session"] for r in ledger.snapshot()["sessions"]], ["c", "a"])


if __name__ == "__main__":
    unittest.main()
