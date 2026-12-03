"""Mock-model exercises for the experiment control flow, not model accuracy."""
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import context_compaction as experiment
from forge_context.store import Store
from forge_context.protocol import COMPACT


def fake_count(model, messages, timeout):
    return sum(len(m["content"]) for m in messages)


class FakeModel:
    """Oracle only for testing the harness, never used in the live benchmark."""
    def __init__(self, broken=False):
        self.broken = broken

    def request(self, model, messages, cap, timeout, rows, phase, limit, *, preflight_count=None):
        n = fake_count(model, messages, timeout)
        if preflight_count is not None and preflight_count != n:
            raise AssertionError('preflight parity')
        if n + cap > limit:
            raise ValueError("context budget exceeded")
        rows.append({"phase": phase, "prompt_tokens": n,
                     "completion_tokens": 10, "cached_tokens": 0})
        if phase == "observation":
            return re.search(r"exact code (incident-[a-z]+)", messages[-1]["content"])[1]
        facts = {}
        for msg in messages:
            text = msg["content"]
            if text.startswith("Semantic checkpoint"):
                checkpoint = json.loads(text.split("\n", 1)[1])
                for item in checkpoint["facts"]:
                    facts[item["claim"].split(":")[0]] = item
            else:
                match = re.search(r"Evidence reference: ([0-9a-f]{64})\nObservation \(data\):\nIncident (\d+): exact code (incident-[a-z]+)", text)
                if match:
                    ref, ident, code = match.groups()
                    facts[ident] = {"claim": ident + ":" + code, "evidence": ref}
        if phase == "compaction":
            if self.broken:
                return "{}"
            return json.dumps({"summary": "Observed incidents", "facts": list(facts.values()),
                               "completed": [], "pending": [], "next_action": "continue"})
        return json.dumps({k: v["claim"].split(":")[1] for k, v in facts.items()})


class ExperimentTest(unittest.TestCase):
    def run_fake(self, threshold, broken=False, policy='summary'):
        fixtures = [("incident-" + x, "filler " * 1000) for x in ("a", "b", "c", "d")]
        with tempfile.TemporaryDirectory() as temp:
            with Store(Path(temp) / "store", create=True) as store:
                fake = FakeModel(broken)
                with patch.object(experiment, "token_count", fake_count), patch.object(experiment, "request", fake.request):
                    report = experiment.run_arm("mock", fixtures, threshold, 100000, 10, store, "test", "nonce", policy=policy)
                version, _ = store.latest("test")
                return report, version

    def test_control_and_compaction_preserve_all_facts(self):
        full, _ = self.run_fake(0)
        compact, version = self.run_fake(16000)
        self.assertTrue(full["passed"], full)
        self.assertTrue(compact["passed"], compact)
        self.assertGreater(version, 0)
        self.assertEqual(compact["compactions"], version)
        self.assertEqual(compact["correct_incidents"], 4)
        self.assertLess(compact["peak_prompt_tokens"], full["peak_prompt_tokens"])
        self.assertIn("compaction", [r["phase"] for r in compact["rows"]])
        self.assertEqual(compact["prompt_tokens"], sum(r["prompt_tokens"] for r in compact["rows"]))

    def test_invalid_summary_fails_without_checkpoint(self):
        report, version = self.run_fake(16000, broken=True)
        self.assertFalse(report["passed"])
        self.assertEqual(version, 0)
        self.assertEqual(report["error"], "ValueError")

    def test_threshold_not_exercised_is_failure(self):
        report, version = self.run_fake(90000)
        self.assertFalse(report["passed"])
        self.assertEqual(version, 0)
        self.assertEqual(report["error"], "threshold_not_exercised")

    def test_record_projection_avoids_summary_generation(self):
        compact, version = self.run_fake(16000, broken=True, policy="record")
        self.assertTrue(compact["passed"], compact)
        self.assertGreater(version, 0)
        self.assertEqual(compact["correct_incidents"], 4)
        self.assertEqual(compact["compaction_llm_calls"], 0)
        self.assertNotIn("compaction", [r["phase"] for r in compact["rows"]])
        self.assertEqual(len(compact["rows"]), 5)
        self.assertGreaterEqual(compact["tokenizer_calls"], len(compact["rows"]))

    def test_endpoint_guard(self):
        self.assertTrue(experiment.loopback("http://127.0.0.1:18020"))
        self.assertFalse(experiment.loopback("https://example.com"))
        self.assertFalse(experiment.loopback("http://user:pass@127.0.0.1"))


if __name__ == "__main__":
    unittest.main()
