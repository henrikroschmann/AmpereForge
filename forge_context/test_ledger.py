import json
from pathlib import Path
import tempfile
import unittest

from forge_context.store import Store
from forge_context.ledger import Ledger


def exchange(i, content="", reasoning=False):
    assistant = {"role": "assistant", "content": content,
                 "tool_calls": [{"id": f"call-{i}", "type": "function",
                                 "function": {"name": "read_file", "arguments": '{"path":"src/main.cs"}'}}]}
    if reasoning:
        assistant["reasoning_content"] = "important reasoning"
    return [assistant, {"role": "tool", "tool_call_id": f"call-{i}",
                        "content": f"UniqueError{i} " + "source code " * 900}]


def count(messages):
    # Character count deliberately substitutes for a real tokenizer in CPU tests.
    return len(json.dumps(messages))


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "memory"
        self.store = Store(self.path, create=True)
        self.store.new_session("a", "fix the bug", ["keep tests"])
        self.store.new_session("b", "other task", [])
        self.ledger = Ledger(self.store)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def append(self, i, **kw):
        return self.ledger.append("a", i-1, "tool_exchange", exchange(i, **kw), note=f"Read source {i}")

    def compact(self, head, version, **kw):
        opts = dict(target_input=18000, output_reserve=100, max_context=100000, keep_recent=1)
        opts.update(kw)
        return self.ledger.compact("a", "system", head, version, count, **opts)

    def test_atomic_tool_boundaries_and_stale_append(self):
        with self.assertRaises(ValueError):
            self.ledger.append("a", 0, "tool_exchange", exchange(1)[:1], note="read")
        self.assertEqual(self.store.refs("a"), [])
        self.append(1)
        with self.assertRaises(ValueError):
            self.ledger.append("a", 0, "tool_exchange", exchange(2), note="read")
        self.assertEqual(len(self.store.refs("a")), 1)
        self.assertEqual(self.ledger.event("a", 1)["messages"], exchange(1))

    def test_exact_search_isolation_and_reopen(self):
        r = self.append(1)
        self.ledger.append("b", 0, "tool_exchange", exchange(2), note="private")
        hits = self.ledger.search("a", "UniqueError1")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["ref"], r["ref"])
        self.assertIn("UniqueError1", hits[0]["text"])
        self.assertEqual(self.ledger.search("a", "UniqueError2"), [])
        with self.assertRaises(KeyError):
            self.store.read("a", self.store.refs("b")[0])
        with Store(self.path) as reopened:
            self.assertEqual(Ledger(reopened).event("a", 1)["messages"], exchange(1))

    def test_incremental_projection_and_exact_recent(self):
        self.append(1)
        self.append(2)
        first = self.compact(2, 0)
        self.assertTrue(first["committed"], first)
        one = self.ledger.snapshot("a", "system")
        self.assertEqual(one.messages[-2:], exchange(2))
        self.assertIn("Archived tool event", one.messages[1]["content"])
        self.append(3)
        second = self.compact(3, 1)
        self.assertTrue(second["committed"], second)
        two = self.ledger.snapshot("a", "system")
        self.assertEqual(one.messages[:2], two.messages[:2])
        self.assertEqual(two.messages[-2:], exchange(3))
        self.assertEqual(second["extra_generation_calls"], 0)

    def test_pin_user_decision_and_unreviewed_reasoning(self):
        self.ledger.append("a", 0, "dialogue", [{"role":"user","content":"Do not change API"}])
        self.ledger.append("a", 1, "decision", [{"role":"assistant","content":"Preserve ABI"}])
        self.append(3, reasoning=True)
        self.append(4)
        self.append(5)
        r = self.compact(5, 0, target_input=30000)
        self.assertTrue(r["committed"], r)
        history = self.ledger.snapshot("a", "system").messages
        self.assertIn({"role":"user","content":"Do not change API"}, history)
        self.assertIn({"role":"assistant","content":"Preserve ABI"}, history)
        self.assertIn(exchange(3, reasoning=True)[0], history)
        self.assertEqual(history[-2:], exchange(5))

    def test_budget_failure_does_not_commit(self):
        self.append(1)
        self.append(2)
        r = self.compact(2, 0, target_input=100)
        self.assertFalse(r["committed"])
        self.assertEqual(self.ledger.snapshot("a", "system").version, 0)

    def test_concurrent_append_invalidates_plan(self):
        self.append(1)
        self.append(2)
        called = False
        def race(messages):
            nonlocal called
            if not called:
                called = True
                self.append(3)
            return count(messages)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.ledger.compact("a", "system", 2, 0, race, target_input=18000,
                                output_reserve=100, max_context=100000, keep_recent=1)
        self.assertEqual(self.ledger.snapshot("a", "system").version, 0)

    def test_evidence_quota_failure_rolls_back(self):
        self.store.quota = 100
        with self.assertRaises(ValueError):
            self.append(1)
        self.assertEqual(self.store.refs("a"), [])
        self.assertEqual(self.ledger.search("a", "UniqueError1"), [])
        self.assertEqual(self.ledger.snapshot("a", "system").head, 0)


if __name__ == "__main__":
    unittest.main()
