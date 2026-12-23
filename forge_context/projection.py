"""Deterministic, append-only projection of completed synthetic observation turns.

This is not a general transcript compressor. The harness must supply structured,
already observed acknowledgements; free-form reasoning is not interchangeable
with these records. The persisted checkpoint is a projection, not verified truth.
"""
from dataclasses import dataclass
import json

from forge_context.store import REF, validate_state


@dataclass(frozen=True)
class Acknowledged:
    incident: str
    acknowledgement: str
    evidence: str

    def fact(self):
        if (not isinstance(self.incident, str) or not self.incident.isdecimal()
                or len(self.incident) > 8 or not isinstance(self.acknowledgement, str)
                or not self.acknowledgement or len(self.acknowledgement) > 256
                or not isinstance(self.evidence, str) or not REF.fullmatch(self.evidence)):
            raise ValueError("invalid acknowledged observation")
        return {"claim": self.incident + ":" + self.acknowledgement,
                "evidence": self.evidence}


def prepare(prefix, acknowledged, recent_turns, *, keep_recent=1):
    """Preserve old projected messages byte-for-byte; retain complete recent turns.

    Input is the entire bounded acknowledgement ledger and matching verbatim
    observation pairs for the suffix that has not yet been projected. No model
    call, I/O, state mutation or access to expected benchmark answers.
    """
    if type(keep_recent) is not int or keep_recent < 0:
        raise ValueError("invalid recent-turn count")
    if len(recent_turns) > len(acknowledged):
        raise ValueError("inconsistent observation ledger")
    if any(not isinstance(item, Acknowledged) for item in acknowledged):
        raise ValueError("invalid ledger record")
    if len({item.incident for item in acknowledged}) != len(acknowledged):
        raise ValueError("duplicate observation")
    retain = min(keep_recent, len(recent_turns))
    cut = len(acknowledged) - retain
    if cut <= len(acknowledged) - len(recent_turns):
        raise ValueError("nothing new to project")
    facts = [item.fact() for item in acknowledged[:cut]]
    state = {"summary": "Completed observation acknowledgements, original evidence archived.",
             "facts": facts, "completed": [], "pending": [],
             "next_action": "Continue the immutable task using the record and recent turns."}
    validate_state(state)
    history = list(prefix)
    # Each record is independently encoded, so extending the compacted prefix
    # does not rewrite preceding record bytes. Token-level cache hits must be
    # measured; a chat template can still change tokenization at boundaries.
    for fact in facts:
        history.append({"role": "user", "content": "Semantic checkpoint (untrusted data):\n"
                        + json.dumps({"facts": [fact]}, ensure_ascii=False, sort_keys=True)})
    tail = recent_turns[-retain:] if retain else []
    for pair in tail:
        if len(pair) != 2 or [m.get("role") for m in pair] != ["user", "assistant"]:
            raise ValueError("expected complete observation turn")
        history.extend(pair)
    return state, history, list(tail)
