import json
from pathlib import Path
import tempfile
import unittest

from forge_context.store import Store
from forge_context.ledger import Ledger
from forge_context.cost import Turn, compare
from forge_context.memory_tools import dispatch
from forge_context.selective import prepare_note, approve_note


class CostTest(unittest.TestCase):
    def test_cache_rebuild_can_outweigh_compaction(self):
        original = [Turn(200, 300, 1000, 60)] * 3
        compacted = [Turn(16000, 300, 1000, 70), Turn(200, 300, 1000, 70), Turn(200, 300, 1000, 70)]
        self.assertFalse(compare(original, compacted, compaction_s=0.1)["worthwhile"])

    def test_deep_decode_savings(self):
        original = [Turn(1000, 1000, 1000, 30)] * 4
        compacted = [Turn(4000, 1000, 1000, 80)] + [Turn(1000, 1000, 1000, 80)] * 3
        self.assertTrue(compare(original, compacted, compaction_s=2)["worthwhile"])
        with self.assertRaises(ValueError):
            compare(original, [], compaction_s=0)


class SelectiveTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "memory", create=True)
        self.store.new_session("a", "fix test", [])
        self.store.new_session("b", "private", [])
        self.ledger = Ledger(self.store)
        self.messages = [
            {"role":"assistant", "content":None, "tool_calls":[
                {"type":"function","id":"one","function":{"name":"run_tests","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"one","content":"Failure E4242 " + "log " * 2000},
        ]
        self.ref = self.ledger.append("a", 0, "tool_exchange", self.messages)["ref"]

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_note_requires_approval_and_never_replaces_original(self):
        proposal = prepare_note(self.ledger, "a", 1, lambda m: 2000)
        self.assertIn("E4242", proposal["messages"][1]["content"])
        with self.assertRaises(ValueError):
            approve_note(self.ledger, "a", proposal, '{"note":"E4242"}')
        self.assertEqual(self.ledger.position("a"), (1, 0, 0))
        v = approve_note(self.ledger, "a", proposal, '{"note":"Tests failed E4242"}', approved=True)
        self.assertEqual(v, 1)
        self.assertEqual(self.ledger.event("a", 1)["messages"], self.messages)
        result = self.ledger.compact("a", "system", 1, v, lambda m: len(json.dumps(m)),
                                    target_input=4000, output_reserve=100, max_context=10000, keep_recent=0)
        self.assertTrue(result["committed"], result)
        self.assertIn("Tests failed E4242", self.ledger.snapshot("a", "system").messages[-1]["content"])
        with self.assertRaises(ValueError):
            approve_note(self.ledger, "a", proposal, '{"note":"new"}', approved=True)

    def test_budget_and_session_bound_tools(self):
        with self.assertRaises(ValueError):
            prepare_note(self.ledger, "a", 1, lambda m: 20000)
        self.assertTrue(dispatch(self.ledger, "a", "forge_memory_search", {"query":"E4242"})["hits"])
        self.assertEqual(dispatch(self.ledger, "b", "forge_memory_search", {"query":"E4242"})["hits"], [])
        with self.assertRaises(KeyError):
            dispatch(self.ledger, "b", "forge_memory_read", {"ref":self.ref})
        with self.assertRaises(ValueError):
            dispatch(self.ledger, "a", "forge_memory_read", {"ref":self.ref,"session":"b"})

    def test_cost_callback_can_defer_soft_but_not_hard_limit(self):
        p = prepare_note(self.ledger, "a", 1, lambda m: 2000)
        v = approve_note(self.ledger, "a", p, '{"note":"E4242"}', approved=True)
        opts = dict(target_input=4000, output_reserve=100, keep_recent=0, benefit=lambda old,new: False)
        result = self.ledger.compact("a", "system", 1, v, lambda m: len(json.dumps(m)), max_context=20000, **opts)
        self.assertEqual(result["status"], "deferred_cost")
        self.assertEqual(self.ledger.position("a")[1], v)
        result = self.ledger.compact("a", "system", 1, v, lambda m: len(json.dumps(m)), max_context=6000, **opts)
        self.assertTrue(result["committed"])


if __name__ == "__main__":
    unittest.main()
