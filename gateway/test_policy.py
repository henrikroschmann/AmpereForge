import unittest
from types import SimpleNamespace
from gateway.policy import choose_waiting, output_budget, check_context, parse_metrics, is_idle


def job(session, queued=99, overtakes=0):
    return SimpleNamespace(session=session, queued=queued, overtakes=overtakes)


class PolicyTest(unittest.TestCase):
    def test_affinity_and_fifo(self):
        jobs = [job("b"), job("a"), job("c")]
        self.assertEqual(choose_waiting(jobs, "a", 100), 1)
        self.assertEqual(choose_waiting(jobs, "a", 100, window=1), 0)
        self.assertEqual(choose_waiting(jobs, "", 100), 0)

    def test_age_and_overtake_protect_every_older_job(self):
        for protected in (job("b", queued=0), job("b", overtakes=1)):
            self.assertEqual(choose_waiting([job("c"), protected, job("a")], "a", 100), 0)
        self.assertEqual(choose_waiting([job("b"), job("a")], "a", 100, max_overtakes=0), 0)

    def test_context_and_output(self):
        self.assertEqual(output_budget({"max_tokens": 10}), 10)
        self.assertEqual(check_context({"token_ids": [1,2]}, 10, 20, 8), 2)
        with self.assertRaises(OverflowError):
            check_context({"token_ids": [1,2,3]}, 10, 20, 8)
        for data in ({}, {"max_tokens": True}, {"max_tokens": 1, "max_completion_tokens": 2},
                     {"max_tokens": 2, "truncate_prompt_tokens": 10}):
            with self.assertRaises(ValueError):
                output_budget(data)

    def test_idle_unknown_is_not_zero(self):
        self.assertFalse(is_idle(parse_metrics("")))
        self.assertFalse(is_idle(parse_metrics("vllm:num_requests_running 0\nvllm:num_requests_waiting NaN")))
        self.assertFalse(is_idle(parse_metrics("vllm:num_requests_running 1\nvllm:num_requests_waiting 0")))
        self.assertTrue(is_idle(parse_metrics('vllm:num_requests_running{engine="0"} 0\nvllm:num_requests_waiting 0')))


if __name__ == "__main__":
    unittest.main()
