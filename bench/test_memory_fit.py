import unittest

from memory_fit import plan


class MemoryFitTest(unittest.TestCase):
    def setUp(self):
        self.data = dict(total_bytes=24000, external_peak_bytes=1000,
                         non_kv_peak_bytes=16000, safety_reserve_bytes=1000,
                         logical_group_bytes=500, logical_group_tokens=100,
                         max_context_tokens=2000, target_input_tokens=900,
                         output_tokens=100, lookahead_tokens=8)

    def test_rounding_and_headroom(self):
        r = plan(self.data)
        self.assertTrue(r["target_fits_estimate"])
        self.assertEqual(r["candidate_pool_bytes"], 6000)
        self.assertEqual(r["candidate_context_tokens"], 1200)
        self.assertEqual(r["required_pool_bytes"], 5500)
        self.assertEqual(r["unallocated_bytes"], 1000)
        self.assertFalse(r["apply_automatically"])

    def test_oversubscribed(self):
        self.data["target_input_tokens"] = 1100
        self.assertFalse(plan(self.data)["target_fits_estimate"])

    def test_negative_available(self):
        self.data["non_kv_peak_bytes"] = 25000
        r = plan(self.data)
        self.assertEqual(r["candidate_pool_bytes"], 0)
        self.assertFalse(r["target_fits_estimate"])

    def test_context_limit(self):
        self.data["max_context_tokens"] = 1000
        self.assertFalse(plan(self.data)["target_fits_estimate"])

    def test_invalid_calibration(self):
        for key, value in (("logical_group_bytes", 0), ("total_bytes", True),
                           ("external_peak_bytes", -1), ("safety_reserve_bytes", 0)):
            with self.assertRaises(ValueError):
                plan(dict(self.data, **{key: value}))


if __name__ == "__main__":
    unittest.main()
