import unittest
from cache_policy_replay import demo, replay


def event(key, blocks, time, cost=1):
    return {"prefix": key, "blocks": blocks, "at_s": time, "rebuild_ms_per_block": cost}


class ReplayTest(unittest.TestCase):
    def test_expensive_prefix_retention(self):
        lru = replay(demo(), 12, "lru")
        cost = replay(demo(), 12, "cost")
        self.assertEqual(lru["estimated_recompute_ms"], 117)
        self.assertEqual(cost["estimated_recompute_ms"], 87)
        self.assertEqual(cost["rows"][-1]["hit_blocks"], 8)

    def test_cost_policy_can_lose(self):
        events = demo()[:3] + [event("B", 3, 3)]
        self.assertGreater(replay(events, 12, "cost")["estimated_recompute_ms"],
                           replay(events, 12, "lru")["estimated_recompute_ms"])

    def test_append_and_shrink(self):
        events = [event("A", 2, 0), event("A", 5, 1), event("A", 3, 2)]
        for policy in ("lru", "cost"):
            result = replay(events, 5, policy)
            self.assertEqual(result["hit_blocks"], 5)
            self.assertEqual(result["miss_blocks"], 5)
            self.assertEqual(result["rows"][-1]["resident_blocks"], 5)

    def test_oversized_is_not_admitted(self):
        result = replay([event("A", 5, 0), event("B", 6, 1), event("A", 5, 2)], 5, "cost")
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["rows"][-1]["hit_blocks"], 5)

    def test_lineages_never_share_by_length(self):
        result = replay([event("A", 4, 0), event("B", 4, 1)], 8, "cost")
        self.assertEqual(result["hit_blocks"], 0)

    def test_invalid_trace(self):
        for events in ([event("A", True, 0)], [event("A", 2, 0, float("nan"))],
                       [event("A", 2, 2), event("B", 2, 1)]):
            with self.assertRaises(ValueError):
                replay(events, 5, "cost")


if __name__ == "__main__":
    unittest.main()
