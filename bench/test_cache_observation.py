import json
import unittest

from kv_event_observer import EventCounter
from offload_evidence import capture, evidence


class EventTest(unittest.TestCase):
    def test_activity_and_privacy(self):
        c = EventCounter()
        c.observe(10, [0.0, [{"type": "BlockStored", "block_hashes": [b"private", 123],
                              "medium": "GPU", "group_idx": 2, "token_ids": [987654321],
                              "session_id": "private session"}], 0])
        c.observe(11, [1.0, [{"type": "BlockRemoved", "block_hashes": [123],
                              "medium": "GPU", "group_idx": 2}]])
        r = c.report()
        self.assertTrue(r["observed_sequence_contiguous"])
        self.assertFalse(r["residency_known"])
        self.assertNotIn("private", json.dumps(r))
        self.assertNotIn("987654321", json.dumps(r))
        self.assertEqual(sum(row["reported_hash_references"] for row in r["counts"]), 3)

    def test_gap_duplicate_malformed(self):
        c = EventCounter()
        c.observe(0, [0, []])
        c.observe(3, [0, []])
        c.observe(3, [0, []])
        c.observe(4, [0, [{"type": "unexpected"}]])
        self.assertEqual(c.gaps, 2)
        self.assertEqual(c.out_of_order, 1)
        self.assertEqual(c.malformed, 1)
        self.assertFalse(c.report()["observed_sequence_contiguous"])

    def test_unknown_group_bounded(self):
        c = EventCounter()
        c.observe(0, [0, [{"type": "BlockStored", "block_hashes": [1],
                          "medium": "private", "group_idx": 999999}]])
        self.assertEqual(c.report()["counts"][0]["group"], "unknown")


class OffloadTest(unittest.TestCase):
    def test_prefer_flat_not_double_count(self):
        samples = [("vllm:kv_offload_load_bytes_total", "{a}", 10),
                   ("vllm:kv_offload_total_bytes_total", '{"CPU_to_GPU"}', 10)]
        before = capture(samples)
        after = capture([(name, label, value+5) for name, label, value in samples])
        self.assertEqual(evidence(before, after)["cpu_to_gpu_bytes"], 5)

    def test_unknown_and_reset(self):
        name = "vllm:kv_offload_load_bytes_total"
        a = capture([(name, "{a}", 10)])
        for b in (capture([]), capture([(name, "{b}", 20)]), capture([(name, "{a}", 9)])):
            self.assertIsNone(evidence(a, b)["load_observed"])


if __name__ == "__main__":
    unittest.main()
