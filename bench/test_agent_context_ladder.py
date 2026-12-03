"""CPU-only unit tests for the agent ladder's streaming and validation logic."""
import json
import unittest

from agent_context_ladder import collect, corpus, delta_metrics, validate_probe


class AgentLadderTests(unittest.TestCase):
    def test_fragmented_tool_call(self):
        facts, colors = ["a", "b", "c"], ["red", "blue", "green"]
        args = json.dumps({"facts": facts, "colors": colors})
        frames = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1",
                "function": {"name": "record_", "arguments": args[:12]}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0,
                "function": {"name": "probe", "arguments": args[12:]}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 175900, "completion_tokens": 40}},
        ]
        times = iter([0.0, 3.0, 4.0, 5.0])
        result = collect(frames, clock=lambda: next(times))
        self.assertTrue(validate_probe(result, facts, colors))
        self.assertFalse(validate_probe(result, facts, list(reversed(colors))))
        self.assertEqual(result["stats"]["ttft_s"], 3.0)
        self.assertEqual(result["stats"]["prompt_tokens"], 175900)

    def test_missing_usage_rejected(self):
        with self.assertRaises(ValueError):
            collect([{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}])

    def test_invalid_args_rejected(self):
        self.assertFalse(validate_probe({"finish": "tool_calls", "calls": [
            {"id": "x", "function": {"name": "record_probe", "arguments": "{"}}
        ]}, [], []))

    def test_corpus_deterministic(self):
        a, facts = corpus(7, 100)
        self.assertEqual((a, facts), corpus(7, 100))
        self.assertNotEqual(a, corpus(8, 100)[0])
        for i, fact in enumerate(facts, 1):
            self.assertIn(f"Repository fact {i}: {fact}.", a)

    def test_counter_reset_not_negative(self):
        self.assertEqual(delta_metrics({"x": 4, "y": 2}, {"x": 1, "y": 5}), {"y": 3})


if __name__ == "__main__":
    unittest.main()
