import json
from pathlib import Path
import tempfile
import unittest

from forge_context.store import Store, validate_state
from forge_context.protocol import replacement, retrieve
from forge_context.projection import Acknowledged, prepare


def state(ref):
    return {"summary": "Investigate failure", "facts": [{"claim": "code E42", "evidence": ref}],
            "completed": ["read log"], "pending": ["test"], "next_action": "verify"}


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "memory"
        self.store = Store(self.path, create=True, quota=128, max_versions=2)
        self.store.new_session("a", "task", ["no changes"])
        self.store.new_session("b", "other", [])

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_exact_unicode_evidence_and_dedup(self):
        ref = self.store.archive("a", "αβγ")
        self.assertEqual(ref, self.store.archive("a", "αβγ"))
        self.assertEqual(self.store.read("a", ref, offset=1, limit=1)["text"], "β")
        self.assertEqual(self.store.refs("a"), [ref])
        with self.assertRaises(KeyError):
            self.store.read("b", ref)

    def test_checkpoint_cas_and_immutable_task(self):
        ref = self.store.archive("a", "E42")
        self.assertEqual(self.store.checkpoint("a", 0, state(ref)), 1)
        with self.assertRaises(ValueError):
            self.store.checkpoint("a", 0, state(ref))
        self.assertEqual(self.store.latest("a"), (1, state(ref)))
        self.assertEqual(self.store.task("a"), {"objective": "task", "constraints": ["no changes"]})
        self.assertEqual(self.store.checkpoint("a", 1, state(ref)), 2)
        with self.assertRaises(ValueError):
            self.store.checkpoint("a", 2, state(ref))

    def test_unknown_reference_rolls_back(self):
        ref = self.store.archive("b", "private")
        with self.assertRaises(ValueError):
            self.store.checkpoint("a", 0, state(ref))
        self.assertEqual(self.store.latest("a"), (0, None))

    def test_quota_and_retrieval_bounds(self):
        ref = self.store.archive("a", "x"*100)
        with self.assertRaises(ValueError):
            self.store.archive("a", "y"*29)
        self.assertEqual(self.store.refs("a"), [ref])
        for bad in ({"retrieve": []}, {"retrieve": [ref, ref]}, {"retrieve": ["../../etc/passwd"]}):
            with self.assertRaises(ValueError):
                retrieve(self.store, "a", bad)
        self.assertEqual(retrieve(self.store, "a", {"retrieve": [ref]})[0]["text"], "x"*100)

    def test_compaction_failure_leaves_checkpoint_and_history(self):
        ref = self.store.archive("a", "source")
        prefix = [{"role": "system", "content": "immutable"}]
        with self.assertRaises(ValueError):
            replacement(self.store, "a", 0, "{}", prefix)
        self.assertEqual(self.store.latest("a"), (0, None))
        version, messages = replacement(self.store, "a", 0, json.dumps(state(ref)), prefix)
        self.assertEqual(version, 1)
        self.assertEqual(messages[0], prefix[0])
        self.assertEqual(len(prefix), 1)
        self.assertIn(ref, messages[1]["content"])

    def test_reopen_persistence(self):
        ref = self.store.archive("a", "source")
        self.store.checkpoint("a", 0, state(ref))
        with Store(self.path) as reopened:
            self.assertEqual(reopened.latest("a"), (1, state(ref)))
            self.assertEqual(reopened.read("a", ref)["text"], "source")

    def test_projection_stable_prefix_and_recent_turn(self):
        prefix = [{"role": "system", "content": "task"}]
        ledger = [Acknowledged(str(i), "actual-"+str(i), self.store.archive("a", "log"+str(i)))
                  for i in range(1, 4)]
        pairs = [[{"role": "user", "content": "log"+str(i)},
                  {"role": "assistant", "content": "actual-"+str(i)}] for i in range(1, 4)]
        state1, history1, tail1 = prepare(prefix, ledger[:2], pairs[:2], keep_recent=1)
        state2, history2, tail2 = prepare(prefix, ledger, tail1+pairs[2:], keep_recent=1)
        self.assertEqual(history1[:2], history2[:2])
        self.assertEqual(history2[-2:], pairs[2])
        self.assertEqual(tail2, pairs[2:])
        self.assertEqual(len(state1["facts"]), 1)
        self.assertEqual(len(state2["facts"]), 2)
        self.store.checkpoint("a", 0, state1)
        self.store.checkpoint("a", 1, state2)
        self.assertEqual(self.store.latest("a")[0], 2)
        with self.assertRaises(ValueError):
            prepare(prefix, ledger, tail2, keep_recent=1)

    def test_schema_rejects_task_override(self):
        ref = self.store.archive("a", "source")
        with self.assertRaises(ValueError):
            validate_state(dict(state(ref), objective="new task"))


if __name__ == "__main__":
    unittest.main()
